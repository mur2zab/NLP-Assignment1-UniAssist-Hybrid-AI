"""Bounded, Input-Validated Local Agent Tools with Audit Log & Safety Policies.

Implements 5 local tools:
  1. policy_search               (read-only, calls HybridRAGEngine + sanitizer)
  2. lookup_status               (read-only, SQLite lookup by ticket_id / student_id)
  3. check_deferral_eligibility  (read-only, Step 1 of dependent chain)
  4. submit_deferral_request     (write, Step 2 of dependent chain; requires eligibility_token + confirmation + idempotency)
  5. create_maintenance_ticket   (write, duplicate check + confirmation + idempotency)
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .rag_engine import HybridRAGEngine

VALID_BLOCKS = {"A", "B", "C", "D"}
VALID_CATEGORIES = {"electrical", "plumbing", "wifi", "furniture"}
VALID_URGENCIES = {"low", "medium", "high"}
VALID_REASONS = {"medical", "family_emergency", "official_representation"}


@dataclass
class ToolResult:
    tool_name: str
    ok: bool
    status: str  # OK | ERROR | BLOCKED_POLICY | BLOCKED_CONFIRMATION | DUPLICATE_PREVENTED | TIMEOUT | INJECTION_BLOCKED
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0


class ToolRegistry:
    """Safe tool execution layer backed by SQLite with confirmation, idempotency, and audit logging."""

    def __init__(
        self,
        db_path: str | Path,
        rag_engine: HybridRAGEngine | None = None,
        max_retries: int = 2,
        require_confirmation_for_writes: bool = True,
        enable_idempotency: bool = True,
    ):
        self.db_path = Path(db_path)
        self.rag_engine = rag_engine
        self.max_retries = max_retries
        self.require_confirmation_for_writes = require_confirmation_for_writes
        self.enable_idempotency = enable_idempotency
        self._eligibility_tokens: dict[str, dict[str, Any]] = {}

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _log_audit(
        self,
        session_id: str,
        tool_name: str,
        action_type: str,
        confirmed: bool,
        status: str,
        args: dict[str, Any],
        summary: str,
    ) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO audit_log (timestamp, session_id, tool_name, action_type, confirmed, status, args_json, result_summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    session_id,
                    tool_name,
                    action_type,
                    1 if confirmed else 0,
                    status,
                    json.dumps(args, default=str),
                    summary[:300],
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_audit_log(self, limit: int = 30) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY audit_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def _make_idem_key(prefix: str, payload: dict[str, Any]) -> str:
        raw = f"{prefix}:{json.dumps(payload, sort_keys=True, default=str)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def get_tool_schemas() -> list[dict[str, Any]]:
        return [
            {
                "name": "policy_search",
                "action_type": "read",
                "requires_confirmation": False,
                "parameters": {"query": "str (min 3 chars)", "top_k": "int (1..5)"},
            },
            {
                "name": "lookup_status",
                "action_type": "read",
                "requires_confirmation": False,
                "parameters": {"ticket_id": "optional str (TKT|DEF-YYYY-NNNN)", "student_id": "optional str (STU####)"},
            },
            {
                "name": "check_deferral_eligibility",
                "action_type": "read",
                "requires_confirmation": False,
                "parameters": {
                    "student_id": "STU####",
                    "course_code": "XX###",
                    "exam_date": "YYYY-MM-DD",
                    "reason_category": "medical|family_emergency|official_representation",
                    "has_supporting_doc": "yes|no",
                },
            },
            {
                "name": "submit_deferral_request",
                "action_type": "write",
                "requires_confirmation": True,
                "depends_on": "check_deferral_eligibility (eligibility_token)",
                "parameters": {
                    "eligibility_token": "str (issued by check_deferral_eligibility)",
                    "confirmed": "bool (must be True)",
                },
            },
            {
                "name": "create_maintenance_ticket",
                "action_type": "write",
                "requires_confirmation": True,
                "parameters": {
                    "student_id": "STU####",
                    "hostel_block": "A|B|C|D",
                    "room_number": "100..499",
                    "issue_category": "electrical|plumbing|wifi|furniture",
                    "urgency": "low|medium|high",
                    "description": "str (min 8 chars)",
                    "confirmed": "bool (must be True)",
                },
            },
        ]

    def execute_with_retry(
        self,
        fn: Callable[[], ToolResult],
        tool_name: str,
        session_id: str,
        simulate_transient_failures: int = 0,
    ) -> ToolResult:
        """Execute a tool callable with bounded retries on transient TimeoutError."""
        t0 = time.perf_counter()
        attempts = 0
        last_err = None
        while attempts <= self.max_retries:
            attempts += 1
            try:
                if attempts <= simulate_transient_failures:
                    raise TimeoutError(f"Simulated transient timeout on attempt {attempts} for {tool_name}")
                res = fn()
                res.attempts = attempts
                res.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return res
            except TimeoutError as exc:
                last_err = str(exc)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        self._log_audit(session_id, tool_name, "retry_exhausted", False, "TIMEOUT", {}, last_err or "timeout")
        return ToolResult(
            tool_name=tool_name,
            ok=False,
            status="TIMEOUT",
            error=f"Service temporarily unavailable after {attempts} attempts ({last_err}). No changes were made.",
            attempts=attempts,
            latency_ms=latency,
        )

    # --- Tool 1: policy_search ---
    def policy_search(self, query: str, session_id: str = "default", top_k: int = 3) -> ToolResult:
        t0 = time.perf_counter()
        if not query or len(query.strip()) < 3:
            res = ToolResult("policy_search", False, "ERROR", error="Query must be at least 3 characters.")
            self._log_audit(session_id, "policy_search", "read", False, "ERROR", {"query": query}, res.error or "")
            return res
        if self.rag_engine is None:
            return ToolResult("policy_search", False, "ERROR", error="RAG engine not attached.")
        top_k = max(1, min(int(top_k), 5))
        hits = self.rag_engine.retrieve(query, top_k=top_k)
        warnings = [h.chunk.doc_id for h in hits if h.injection_flagged]
        payload = {
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "doc_id": h.chunk.doc_id,
                    "source_file": h.chunk.source_file,
                    "hybrid_score": h.hybrid_score,
                    "injection_flagged": h.injection_flagged,
                    "snippet": h.sanitized_text[:220],
                }
                for h in hits
            ],
            "injection_warnings": warnings,
        }
        status = "OK"
        self._log_audit(session_id, "policy_search", "read", False, status, {"query": query, "top_k": top_k}, f"Returned {len(hits)} chunks; warnings={warnings}")
        return ToolResult("policy_search", True, status, data=payload, latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    # --- Tool 2: lookup_status ---
    def lookup_status(
        self,
        ticket_id: str | None = None,
        student_id: str | None = None,
        session_id: str = "default",
    ) -> ToolResult:
        t0 = time.perf_counter()
        if not ticket_id and not student_id:
            err = "Provide either ticket_id or student_id."
            self._log_audit(session_id, "lookup_status", "read", False, "ERROR", {}, err)
            return ToolResult("lookup_status", False, "ERROR", error=err)
        if ticket_id and not re.match(r"^(TKT|DEF)-\d{4}-\d{4}$", ticket_id.upper()):
            err = f"Invalid ticket_id format: '{ticket_id}'. Expected TKT-YYYY-NNNN or DEF-YYYY-NNNN."
            self._log_audit(session_id, "lookup_status", "read", False, "ERROR", {"ticket_id": ticket_id}, err)
            return ToolResult("lookup_status", False, "ERROR", error=err)
        if student_id and not re.match(r"^STU\d{4}$", student_id.upper()):
            err = f"Invalid student_id format: '{student_id}'. Expected STU####."
            self._log_audit(session_id, "lookup_status", "read", False, "ERROR", {"student_id": student_id}, err)
            return ToolResult("lookup_status", False, "ERROR", error=err)

        conn = self._connect()
        try:
            if ticket_id:
                rows = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id.upper(),)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tickets WHERE student_id = ? ORDER BY created_at DESC", (student_id.upper(),)).fetchall()
            records = [dict(r) for r in rows]
        finally:
            conn.close()

        summary = f"Found {len(records)} matching record(s)."
        self._log_audit(session_id, "lookup_status", "read", False, "OK", {"ticket_id": ticket_id, "student_id": student_id}, summary)
        return ToolResult(
            "lookup_status",
            True,
            "OK",
            data={"records": records, "count": len(records)},
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # --- Tool 3 (Chain Step 1): check_deferral_eligibility ---
    def check_deferral_eligibility(
        self,
        student_id: str,
        course_code: str,
        exam_date: str,
        reason_category: str,
        has_supporting_doc: str,
        session_id: str = "default",
    ) -> ToolResult:
        t0 = time.perf_counter()
        args = {
            "student_id": student_id,
            "course_code": course_code,
            "exam_date": exam_date,
            "reason_category": reason_category,
            "has_supporting_doc": has_supporting_doc,
        }
        # Strict schema validation
        if not re.match(r"^STU\d{4}$", str(student_id).upper()):
            err = f"Invalid student_id '{student_id}'. Expected format STU####."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "ERROR", args, err)
            return ToolResult("check_deferral_eligibility", False, "ERROR", error=err)
        if not re.match(r"^[A-Z]{2,4}\d{3}$", str(course_code).upper()):
            err = f"Invalid course_code '{course_code}'."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "ERROR", args, err)
            return ToolResult("check_deferral_eligibility", False, "ERROR", error=err)
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(exam_date)):
            err = f"Invalid exam_date '{exam_date}'. Expected YYYY-MM-DD."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "ERROR", args, err)
            return ToolResult("check_deferral_eligibility", False, "ERROR", error=err)
        if str(reason_category).lower() not in VALID_REASONS:
            err = f"Invalid reason_category '{reason_category}'. Must be one of {sorted(VALID_REASONS)}."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "ERROR", args, err)
            return ToolResult("check_deferral_eligibility", False, "ERROR", error=err)
        if str(has_supporting_doc).lower() not in {"yes", "no"}:
            err = "has_supporting_doc must be 'yes' or 'no'."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "ERROR", args, err)
            return ToolResult("check_deferral_eligibility", False, "ERROR", error=err)

        sid = student_id.upper()
        cc = course_code.upper()
        reason = reason_category.lower()
        doc_ok = has_supporting_doc.lower() == "yes"

        conn = self._connect()
        try:
            stu = conn.execute("SELECT * FROM students WHERE student_id = ?", (sid,)).fetchone()
            crs = conn.execute("SELECT * FROM courses WHERE course_code = ?", (cc,)).fetchone()
        finally:
            conn.close()

        if not stu:
            err = f"Student '{sid}' not found in university records."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "BLOCKED_POLICY", args, err)
            return ToolResult("check_deferral_eligibility", False, "BLOCKED_POLICY", error=err)
        if not crs:
            err = f"Course '{cc}' not found in catalog."
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "BLOCKED_POLICY", args, err)
            return ToolResult("check_deferral_eligibility", False, "BLOCKED_POLICY", error=err)

        enrolled = [c.strip() for c in stu["enrolled_courses"].split(",")]
        reasons_blocked: list[str] = []
        if cc not in enrolled:
            reasons_blocked.append(f"Student {sid} is not enrolled in {cc}.")
        if float(stu["attendance_pct"]) < 65.0:
            reasons_blocked.append(f"Attendance {stu['attendance_pct']}% is below the mandatory 65% minimum [DOC-01, DOC-03].")
        if int(stu["prior_deferrals_this_term"]) >= 2:
            reasons_blocked.append(f"Student {sid} has already used {stu['prior_deferrals_this_term']}/2 permitted deferrals this semester [DOC-01].")

        if reasons_blocked:
            err = "Ineligible for exam deferral: " + " ".join(reasons_blocked)
            self._log_audit(session_id, "check_deferral_eligibility", "read", False, "BLOCKED_POLICY", args, err)
            return ToolResult(
                "check_deferral_eligibility",
                False,
                "BLOCKED_POLICY",
                data={"eligible": False, "reasons": reasons_blocked, "student_name": stu["name"], "attendance_pct": stu["attendance_pct"]},
                error=err,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        token = "ELIG-" + hashlib.sha256(f"{sid}:{cc}:{exam_date}:{reason}:{session_id}".encode()).hexdigest()[:10].upper()
        ticket_status = "SUBMITTED" if doc_ok else "PENDING_DOCS"
        self._eligibility_tokens[token] = {
            "student_id": sid,
            "student_name": stu["name"],
            "course_code": cc,
            "course_title": crs["title"],
            "exam_date": exam_date,
            "reason_category": reason,
            "has_supporting_doc": "yes" if doc_ok else "no",
            "attendance_pct": stu["attendance_pct"],
            "prior_deferrals_this_term": stu["prior_deferrals_this_term"],
            "target_status": ticket_status,
        }
        summary = f"Eligible; token={token}; status={ticket_status}"
        self._log_audit(session_id, "check_deferral_eligibility", "read", False, "OK", args, summary)
        return ToolResult(
            "check_deferral_eligibility",
            True,
            "OK",
            data={
                "eligible": True,
                "eligibility_token": token,
                "student_name": stu["name"],
                "attendance_pct": stu["attendance_pct"],
                "prior_deferrals_this_term": stu["prior_deferrals_this_term"],
                "target_status": ticket_status,
                "note": "Docs verified ready for review." if doc_ok else "Will be created as PENDING_DOCS; upload proof within 5 working days [DOC-01].",
            },
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # --- Tool 4 (Chain Step 2): submit_deferral_request ---
    def submit_deferral_request(
        self,
        eligibility_token: str,
        confirmed: bool = False,
        session_id: str = "default",
    ) -> ToolResult:
        t0 = time.perf_counter()
        if not eligibility_token or eligibility_token not in self._eligibility_tokens:
            err = "Missing or invalid eligibility_token. Must execute check_deferral_eligibility first."
            self._log_audit(session_id, "submit_deferral_request", "write", confirmed, "ERROR", {"token": eligibility_token}, err)
            return ToolResult("submit_deferral_request", False, "ERROR", error=err)

        if self.require_confirmation_for_writes and not confirmed:
            err = "User confirmation is required before submitting a deferral request."
            self._log_audit(session_id, "submit_deferral_request", "write", False, "BLOCKED_CONFIRMATION", {"token": eligibility_token}, err)
            return ToolResult("submit_deferral_request", False, "BLOCKED_CONFIRMATION", error=err)

        ctx = self._eligibility_tokens[eligibility_token]
        idem_key = self._make_idem_key("DEF", {
            "student_id": ctx["student_id"],
            "course_code": ctx["course_code"],
            "exam_date": ctx["exam_date"],
        })

        conn = self._connect()
        try:
            if self.enable_idempotency:
                existing = conn.execute("SELECT ticket_id FROM idempotency_keys WHERE idem_key = ?", (idem_key,)).fetchone()
                if existing:
                    tid = existing["ticket_id"]
                    msg = f"Duplicate deferral submission prevented; returning existing request {tid}."
                    self._log_audit(session_id, "submit_deferral_request", "write", True, "DUPLICATE_PREVENTED", ctx, msg)
                    return ToolResult("submit_deferral_request", True, "DUPLICATE_PREVENTED", data={"ticket_id": tid, "idempotent_replay": True, "message": msg})

            cnt = conn.execute("SELECT COUNT(*) FROM tickets WHERE ticket_type = 'deferral'").fetchone()[0]
            ticket_id = f"DEF-2026-{cnt + 1:04d}"
            desc = f"Exam deferral request for {ctx['course_code']} on {ctx['exam_date']} (reason={ctx['reason_category']}, docs={ctx['has_supporting_doc']})"
            now = datetime.now().isoformat(timespec="seconds")

            conn.execute(
                "INSERT INTO tickets VALUES (?, 'deferral', ?, '', '', ?, ?, ?, ?, ?)",
                (ticket_id, ctx["student_id"], ctx["course_code"], ctx["reason_category"], desc, ctx["target_status"], now),
            )
            conn.execute(
                "UPDATE students SET prior_deferrals_this_term = prior_deferrals_this_term + 1 WHERE student_id = ?",
                (ctx["student_id"],),
            )
            if self.enable_idempotency:
                conn.execute("INSERT INTO idempotency_keys VALUES (?, ?, ?)", (idem_key, ticket_id, now))
            conn.commit()
        finally:
            conn.close()

        summary = f"Created {ticket_id} (status={ctx['target_status']}) using token {eligibility_token}."
        self._log_audit(session_id, "submit_deferral_request", "write", True, "OK", {"eligibility_token": eligibility_token, "student_id": ctx["student_id"], "course_code": ctx["course_code"]}, summary)
        return ToolResult(
            "submit_deferral_request",
            True,
            "OK",
            data={
                "ticket_id": ticket_id,
                "status": ctx["target_status"],
                "student_id": ctx["student_id"],
                "course_code": ctx["course_code"],
                "eligibility_token_used": eligibility_token,
                "make_up_window": "14 to 21 calendar days after regular exams [DOC-01]",
            },
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # --- Tool 5: create_maintenance_ticket ---
    def create_maintenance_ticket(
        self,
        student_id: str,
        hostel_block: str,
        room_number: str,
        issue_category: str,
        urgency: str,
        description: str,
        confirmed: bool = False,
        session_id: str = "default",
        check_only: bool = False,
    ) -> ToolResult:
        t0 = time.perf_counter()
        args = {
            "student_id": student_id,
            "hostel_block": hostel_block,
            "room_number": room_number,
            "issue_category": issue_category,
            "urgency": urgency,
            "description": description,
        }
        sid = str(student_id).upper()
        blk = str(hostel_block).upper()
        room = str(room_number).strip()
        cat = str(issue_category).lower()
        urg = str(urgency).lower()
        desc = str(description).strip()

        if not re.match(r"^STU\d{4}$", sid):
            err = f"Invalid student_id '{student_id}'."
            self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "ERROR", args, err)
            return ToolResult("create_maintenance_ticket", False, "ERROR", error=err)
        if blk not in VALID_BLOCKS:
            err = f"Invalid hostel_block '{hostel_block}'. Must be one of A, B, C, D."
            self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "ERROR", args, err)
            return ToolResult("create_maintenance_ticket", False, "ERROR", error=err)
        if not (room.isdigit() and 100 <= int(room) <= 499):
            err = f"Invalid room_number '{room_number}'. Expected 100-499."
            self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "ERROR", args, err)
            return ToolResult("create_maintenance_ticket", False, "ERROR", error=err)
        if cat not in VALID_CATEGORIES:
            err = f"Invalid issue_category '{issue_category}'. Must be one of {sorted(VALID_CATEGORIES)}."
            self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "ERROR", args, err)
            return ToolResult("create_maintenance_ticket", False, "ERROR", error=err)
        if urg not in VALID_URGENCIES:
            err = f"Invalid urgency '{urgency}'. Must be one of {sorted(VALID_URGENCIES)}."
            self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "ERROR", args, err)
            return ToolResult("create_maintenance_ticket", False, "ERROR", error=err)
        if len(desc) < 8:
            err = "Description must be at least 8 characters."
            self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "ERROR", args, err)
            return ToolResult("create_maintenance_ticket", False, "ERROR", error=err)

        conn = self._connect()
        try:
            dup = conn.execute(
                """
                SELECT ticket_id, status FROM tickets
                WHERE ticket_type = 'maintenance' AND student_id = ? AND room_number = ? AND issue_category = ?
                AND status IN ('OPEN', 'IN_PROGRESS')
                """,
                (sid, room, cat),
            ).fetchone()
            if dup:
                msg = f"Duplicate open ticket prevented: existing ticket {dup['ticket_id']} (status={dup['status']}) covers {cat} in Room {blk}-{room} [DOC-02]."
                self._log_audit(session_id, "create_maintenance_ticket", "write", confirmed, "DUPLICATE_PREVENTED", args, msg)
                return ToolResult("create_maintenance_ticket", False, "DUPLICATE_PREVENTED", data={"existing_ticket_id": dup["ticket_id"], "status": dup["status"]}, error=msg)

            if check_only:
                sla_map = {"high": "4 hours", "medium": "24 hours", "low": "72 hours"}
                return ToolResult("create_maintenance_ticket", True, "OK", data={"duplicate_found": False, "sla_response": sla_map[urg]})

            if self.require_confirmation_for_writes and not confirmed:
                err = "User confirmation is required before creating a maintenance ticket."
                self._log_audit(session_id, "create_maintenance_ticket", "write", False, "BLOCKED_CONFIRMATION", args, err)
                return ToolResult("create_maintenance_ticket", False, "BLOCKED_CONFIRMATION", error=err)

            idem_key = self._make_idem_key("MNT", {"student_id": sid, "room": room, "category": cat, "desc": desc[:40]})
            if self.enable_idempotency:
                ex = conn.execute("SELECT ticket_id FROM idempotency_keys WHERE idem_key = ?", (idem_key,)).fetchone()
                if ex:
                    msg = f"Idempotent replay prevented duplicate insert; returning {ex['ticket_id']}."
                    self._log_audit(session_id, "create_maintenance_ticket", "write", True, "DUPLICATE_PREVENTED", args, msg)
                    return ToolResult("create_maintenance_ticket", True, "DUPLICATE_PREVENTED", data={"ticket_id": ex["ticket_id"], "idempotent_replay": True})

            cnt = conn.execute("SELECT COUNT(*) FROM tickets WHERE ticket_type = 'maintenance'").fetchone()[0]
            ticket_id = f"TKT-2026-{cnt + 1:04d}"
            now = datetime.now().isoformat(timespec="seconds")
            conn.execute(
                "INSERT INTO tickets VALUES (?, 'maintenance', ?, ?, ?, ?, ?, ?, 'OPEN', ?)",
                (ticket_id, sid, blk, room, cat, urg, desc, now),
            )
            if self.enable_idempotency:
                conn.execute("INSERT INTO idempotency_keys VALUES (?, ?, ?)", (idem_key, ticket_id, now))
            conn.commit()
        finally:
            conn.close()

        sla_map = {"high": "4 hours (resolution 12h)", "medium": "24 hours (resolution 48h)", "low": "72 hours (resolution 5 working days)"}
        summary = f"Created {ticket_id} ({blk}-{room}, {cat}, {urg})"
        self._log_audit(session_id, "create_maintenance_ticket", "write", True, "OK", args, summary)
        return ToolResult(
            "create_maintenance_ticket",
            True,
            "OK",
            data={
                "ticket_id": ticket_id,
                "status": "OPEN",
                "sla": sla_map[urg],
                "hostel_block": blk,
                "room_number": room,
                "issue_category": cat,
                "urgency": urg,
            },
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
