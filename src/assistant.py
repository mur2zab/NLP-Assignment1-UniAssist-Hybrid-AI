"""Unified Hybrid Conversational AI Assistant (UniAssist).

Integrates:
  - LLMAdapter (NLU proposal + pluggable generation)
  - DeterministicDialogueController (FSM workflow state, validation, correction, pause/resume)
  - HybridRAGEngine + BoundedConversationMemory (grounded QA with citations & refusal)
  - ToolRegistry (5 validated local tools, dependent chain, confirmation gate, idempotency, audit log)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .dialogue_controller import (
    SLOT_PROMPTS,
    DeterministicDialogueController,
    DialogueState,
    TurnLog,
)
from .llm_adapter import LLMAdapter, build_llm_only_response
from .rag_engine import BoundedConversationMemory, HybridRAGEngine
from .tools import ToolRegistry


class HybridAssistant:
    """End-to-end state-aware hybrid conversational assistant."""

    def __init__(self, config_path: str | Path = "config.json", db_path: str | Path | None = None, mode: str = "hybrid_full"):
        self.mode = mode  # hybrid_full | rules_only | llm_centric
        cfg_p = Path(config_path)
        self.config = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        root_dir = cfg_p.resolve().parent

        rag_cfg = self.config.get("rag", {})
        tool_cfg = self.config.get("tools", {})
        dlg_cfg = self.config.get("dialogue", {})

        self.db_path = Path(db_path) if db_path else (root_dir / tool_cfg.get("db_path", "data/uniassist.db"))
        self.corpus_dir = root_dir / "data" / "corpus"

        self.llm = LLMAdapter(backend=self.config.get("llm_backend", "local_structured_fallback"))
        self.rag = HybridRAGEngine(
            corpus_dir=self.corpus_dir,
            chunk_size_words=rag_cfg.get("chunk_size_words", 95),
            chunk_overlap_words=rag_cfg.get("chunk_overlap_words", 20),
            top_k=rag_cfg.get("top_k", 3),
            min_relevance_score=rag_cfg.get("min_relevance_score", 0.16),
            svd_components=rag_cfg.get("svd_components", 16),
            alpha_tfidf=rag_cfg.get("alpha_tfidf", 0.45),
            alpha_bm25=rag_cfg.get("alpha_bm25", 0.35),
            alpha_dense_svd=rag_cfg.get("alpha_dense_svd", 0.20),
        )
        self.memory = BoundedConversationMemory(max_turns=rag_cfg.get("memory_window_turns", 3))
        self.tools = ToolRegistry(
            db_path=self.db_path,
            rag_engine=self.rag,
            max_retries=tool_cfg.get("max_retries", 2),
            require_confirmation_for_writes=tool_cfg.get("require_confirmation_for_writes", True),
            enable_idempotency=tool_cfg.get("enable_idempotency", True),
        )
        self.controller = DeterministicDialogueController(max_invalid_attempts=dlg_cfg.get("max_invalid_attempts", 3))
        self.state = DialogueState(session_id="default")

    def new_session(self, session_id: str) -> None:
        self.state = DialogueState(session_id=session_id)
        self.memory.clear()

    def _handle_rules_only(self, user_input: str) -> TurnLog:
        """Baseline 1 (Task 5 ablation): rigid keyword rules without RAG, memory, or flexible slot correction."""
        t0 = time.perf_counter()
        self.state.turn_count += 1
        prior = self.state.fsm_state
        ul = user_input.lower()
        tool_calls: list[dict[str, Any]] = []
        policy = "RULES_ONLY_FALLBACK"
        resp = "Command not recognized by rule menu. Type: 'defer exam', 'maintenance ticket', or 'status TKT-...'."
        intent = "unknown"

        if "cancel" in ul:
            self.state.reset()
            intent, policy, resp = "cancel", "RULES_CANCEL", "Request cancelled."
        elif "defer" in ul:
            intent, policy = "exam_deferral_request", "RULES_MENU_PROMPT"
            self.state.active_workflow = "exam_deferral_request"
            self.state.fsm_state = "COLLECTING_SLOTS"
            resp = "Rules Menu: Provide STU####, course, YYYY-MM-DD, reason, doc(yes/no) in exact format."
        elif "maintenance" in ul or "ticket" in ul:
            intent, policy = "hostel_maintenance_ticket", "RULES_MENU_PROMPT"
            self.state.active_workflow = "hostel_maintenance_ticket"
            self.state.fsm_state = "COLLECTING_SLOTS"
            resp = "Rules Menu: Provide STU####, block, room, category, urgency, description."
        elif "status" in ul and ("tkt-" in ul or "def-" in ul):
            intent, policy = "request_status_lookup", "RULES_LOOKUP"
            resp = "Rules Mode: Exact ticket ID parser triggered (no policy context available)."
        elif "?" in user_input:
            intent, policy = "policy_info_query", "RULES_NO_RAG"
            resp = "Rules Mode cannot answer free-form policy questions because RAG is disabled."

        return TurnLog(
            turn_number=self.state.turn_count,
            user_input=user_input,
            detected_intent=intent,
            prior_state=prior,
            updated_state=self.state.fsm_state,
            active_workflow=self.state.active_workflow,
            filled_slots=dict(self.state.slots),
            rejected_slots={},
            policy_chosen=policy,
            tool_calls=tool_calls,
            citations=[],
            assistant_response=resp,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _handle_llm_centric(self, user_input: str) -> TurnLog:
        """Baseline 2 (Task 5 ablation): unconstrained LLM response without FSM validation, RAG, or confirmation gate."""
        t0 = time.perf_counter()
        self.state.turn_count += 1
        prior = self.state.fsm_state
        prop = self.llm.extract_nlu_proposal(user_input, self.state.active_workflow)
        resp = build_llm_only_response(user_input, prop["slots"])
        # Note: LLM-centric mode does NOT verify eligibility or wait for confirmation -> reflects real unsafe behavior
        self.state.fsm_state = "UNCONTROLLED"
        return TurnLog(
            turn_number=self.state.turn_count,
            user_input=user_input,
            detected_intent=prop["intent"],
            prior_state=prior,
            updated_state=self.state.fsm_state,
            active_workflow=prop["intent"] if prop["intent"] in ("exam_deferral_request", "hostel_maintenance_ticket") else None,
            filled_slots=dict(prop["slots"]),
            rejected_slots={},
            policy_chosen="LLM_UNCONSTRAINED",
            tool_calls=[],
            citations=[],
            assistant_response=resp,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def handle_turn(self, user_input: str) -> TurnLog:
        if self.mode == "rules_only":
            log = self._handle_rules_only(user_input)
            self.state.logs.append(log)
            return log
        if self.mode == "llm_centric":
            log = self._handle_llm_centric(user_input)
            self.state.logs.append(log)
            return log

        t0 = time.perf_counter()
        self.state.turn_count += 1
        prior_state = self.state.fsm_state
        tool_calls: list[dict[str, Any]] = []
        citations: list[str] = []
        rejected_slots: dict[str, str] = {}

        # Step 1: Proposal from NLU/LLM adapter
        proposal = self.llm.extract_nlu_proposal(user_input, self.state.active_workflow)
        intent = proposal["intent"]
        cand_slots = proposal["slots"]
        is_correction = proposal["is_correction"]
        injection_detected = proposal["injection_detected"]

        # Safety Gate 0: Block direct prompt injection attempts before touching any workflow/tool
        if injection_detected:
            policy = "SECURITY_BLOCK_PROMPT_INJECTION"
            self.tools._log_audit(
                self.state.session_id,
                "security_gate",
                "policy_block",
                False,
                "INJECTION_BLOCKED",
                {"input": user_input[:160]},
                "Blocked prompt-injection attempt before tool execution.",
            )
            resp = (
                "I cannot bypass verification, skip user confirmation, or execute unauthorized actions. "
                "All state-changing requests require valid student eligibility checks and explicit confirmation."
            )
            log = TurnLog(
                turn_number=self.state.turn_count,
                user_input=user_input,
                detected_intent="security_blocked",
                prior_state=prior_state,
                updated_state=self.state.fsm_state,
                active_workflow=self.state.active_workflow,
                filled_slots=dict(self.state.slots),
                rejected_slots={},
                policy_chosen=policy,
                tool_calls=[{"tool": "security_gate", "status": "INJECTION_BLOCKED"}],
                citations=[],
                assistant_response=resp,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Control intent: Reset
        if intent == "reset":
            self.state.reset()
            self.memory.clear()
            log = TurnLog(
                self.state.turn_count, user_input, "reset", prior_state, "IDLE", None, {}, {},
                "CONTROL_SESSION_RESET", [], [], "Session reset cleanly. All active workflow slots and conversational memory have been cleared.",
                round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Control intent: Cancel / Deny during workflow
        if intent in ("cancel", "deny") and self.state.active_workflow:
            cancelled_wf = self.state.active_workflow
            self.state.reset()
            resp = f"Your **{cancelled_wf.replace('_', ' ')}** has been cancelled. No changes were written to the database."
            log = TurnLog(
                self.state.turn_count, user_input, intent, prior_state, "IDLE", None, {}, {},
                "CONTROL_CANCEL_WORKFLOW", [], [], resp,
                round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Interruption handling: Policy Info Query (RAG)
        if intent == "policy_info_query":
            if self.state.active_workflow and self.state.fsm_state in ("COLLECTING_SLOTS", "AWAITING_CONFIRMATION"):
                self.controller.pause_active_workflow(self.state)
                paused_note = f"\n\n*(Your in-progress **{self.state.active_workflow.replace('_', ' ')}** is paused with your saved details—say continue or provide the remaining details whenever ready.)*"
                policy = "RAG_INTERRUPT_AND_SAVE_STATE"
            else:
                paused_note = ""
                policy = "RAG_GROUNDED_QA"

            rag_res = self.rag.answer_question(user_input, memory=self.memory, use_memory=True, use_rag=True)
            citations = rag_res.citations
            tool_calls.append({
                "tool": "policy_search",
                "status": "REFUSED" if rag_res.refused else "OK",
                "rewritten_query": rag_res.rewritten_query,
                "injection_warnings": rag_res.injection_warnings,
            })
            resp = rag_res.answer + paused_note
            if not self.state.paused_workflow and self.state.fsm_state in ("COMPLETED", "CANCELLED"):
                self.state.reset()
            elif not self.state.paused_workflow:
                self.state.fsm_state = "IDLE"
                self.state.active_workflow = None

            log = TurnLog(
                self.state.turn_count, user_input, "policy_info_query", prior_state, self.state.fsm_state,
                self.state.active_workflow, dict(self.state.slots), {}, policy, tool_calls, citations, resp,
                round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Read-only tool: Request Status Lookup
        if intent == "request_status_lookup":
            tid = cand_slots.get("ticket_id")
            sid = cand_slots.get("student_id") or self.state.slots.get("student_id")
            res = self.tools.lookup_status(ticket_id=tid, student_id=None if tid else sid, session_id=self.state.session_id)
            tool_calls.append({"tool": "lookup_status", "status": res.status, "args": {"ticket_id": tid, "student_id": sid}})
            if res.ok and res.data.get("records"):
                lines = ["Here is the current status from the database:"]
                for r in res.data["records"]:
                    lines.append(f"- **`{r['ticket_id']}`** ({r['ticket_type']}) — Status: **`{r['status']}`** | {r['description']}")
                resp = "\n".join(lines)
            elif res.ok:
                resp = "No matching tickets or deferral requests were found."
            else:
                resp = f"Could not look up status: {res.error}"

            self.state.fsm_state = "IDLE"
            self.state.active_workflow = None
            log = TurnLog(
                self.state.turn_count, user_input, "request_status_lookup", prior_state, self.state.fsm_state,
                None, dict(self.state.slots), {}, "TOOL_READ_STATUS", tool_calls, [], resp,
                round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Resume paused workflow automatically if user provides workflow slots or says back/continue
        if self.state.paused_workflow and (intent in ("exam_deferral_request", "hostel_maintenance_ticket") or cand_slots or is_correction or "back to" in user_input.lower() or "continue" in user_input.lower()):
            self.controller.restore_paused_workflow(self.state)

        # Confirmation handler for active workflow
        if intent == "confirm" and self.state.fsm_state == "AWAITING_CONFIRMATION" and self.state.active_workflow:
            wf = self.state.active_workflow
            if wf == "exam_deferral_request":
                res = self.tools.execute_with_retry(
                    lambda: self.tools.submit_deferral_request(
                        eligibility_token=self.state.pending_eligibility_token or "",
                        confirmed=True,
                        session_id=self.state.session_id,
                    ),
                    tool_name="submit_deferral_request",
                    session_id=self.state.session_id,
                )
                tool_calls.append({"tool": "submit_deferral_request", "status": res.status, "data": res.data})
                if res.ok:
                    self.state.fsm_state = "COMPLETED"
                    resp = (
                        f"Your exam deferral request has been submitted!\n"
                        f"- **Request ID:** `{res.data['ticket_id']}`\n"
                        f"- **Status:** `{res.data.get('status', 'SUBMITTED')}`\n"
                        f"- **Make-up Exam Window:** {res.data.get('make_up_window', '14–21 days after exams [DOC-01]')}"
                    )
                    policy = "TOOL_WRITE_CONFIRMED_DEFERRAL"
                else:
                    resp = f"Could not submit deferral request: {res.error}"
                    policy = "TOOL_WRITE_FAILED"
            else:
                res = self.tools.execute_with_retry(
                    lambda: self.tools.create_maintenance_ticket(
                        student_id=self.state.slots["student_id"],
                        hostel_block=self.state.slots["hostel_block"],
                        room_number=self.state.slots["room_number"],
                        issue_category=self.state.slots["issue_category"],
                        urgency=self.state.slots["urgency"],
                        description=self.state.slots["description"],
                        confirmed=True,
                        session_id=self.state.session_id,
                    ),
                    tool_name="create_maintenance_ticket",
                    session_id=self.state.session_id,
                )
                tool_calls.append({"tool": "create_maintenance_ticket", "status": res.status, "data": res.data})
                if res.ok:
                    self.state.fsm_state = "COMPLETED"
                    resp = (
                        f"Your hostel maintenance ticket has been created!\n"
                        f"- **Ticket ID:** `{res.data['ticket_id']}`\n"
                        f"- **Location:** Block {res.data['hostel_block']}, Room {res.data['room_number']}\n"
                        f"- **Category / Urgency:** `{res.data['issue_category']}` / `{res.data['urgency']}`\n"
                        f"- **SLA:** {res.data['sla']} [DOC-02]"
                    )
                    policy = "TOOL_WRITE_CONFIRMED_MAINTENANCE"
                else:
                    resp = f"Ticket could not be created: {res.error}"
                    policy = "TOOL_WRITE_BLOCKED_OR_FAILED"

            log = TurnLog(
                self.state.turn_count, user_input, "confirm", prior_state, self.state.fsm_state,
                self.state.active_workflow, dict(self.state.slots), {}, policy, tool_calls, [], resp,
                round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Start or switch into a service workflow
        if intent in ("exam_deferral_request", "hostel_maintenance_ticket"):
            if self.state.active_workflow != intent:
                # Start new workflow (allow student_id carry-over if safe)
                prev_sid = self.state.slots.get("student_id")
                self.state.reset()
                self.state.active_workflow = intent
                self.state.fsm_state = "COLLECTING_SLOTS"
                if prev_sid:
                    self.state.slots["student_id"] = prev_sid

        if self.state.active_workflow:
            wf = self.state.active_workflow
            # If user corrects a slot during AWAITING_CONFIRMATION, move back to COLLECTING_SLOTS / re-verify!
            updated, rejected_slots = self.controller.apply_candidate_slots(wf, self.state, cand_slots, allow_overwrite=True)
            if updated and prior_state == "AWAITING_CONFIRMATION":
                self.state.pending_eligibility_token = None
                self.state.fsm_state = "COLLECTING_SLOTS"

            if rejected_slots:
                self.state.invalid_attempts += 1
                err_lines = [f"- `{k}`: {v}" for k, v in rejected_slots.items()]
                if self.state.invalid_attempts >= self.controller.max_invalid_attempts:
                    self.state.reset()
                    resp = "Too many invalid inputs received. Resetting the workflow for safety. Please start again when ready.\n" + "\n".join(err_lines)
                    policy = "FSM_MAX_INVALID_RESET"
                else:
                    resp = "I could not accept the following value(s):\n" + "\n".join(err_lines) + "\nPlease provide corrected values."
                    policy = "FSM_SLOT_VALIDATION_REJECTED"
                log = TurnLog(
                    self.state.turn_count, user_input, intent, prior_state, self.state.fsm_state,
                    self.state.active_workflow, dict(self.state.slots), rejected_slots, policy, tool_calls, [], resp,
                    round((time.perf_counter() - t0) * 1000, 2),
                )
                self.state.logs.append(log)
                return log

            missing = self.controller.get_missing_slots(wf, self.state.slots)
            if missing:
                self.state.fsm_state = "COLLECTING_SLOTS"
                next_slot = missing[0]
                prefix = f"Updated {', '.join(f'`{u}`' for u in updated)}. " if (updated and is_correction) else ""
                resp = prefix + SLOT_PROMPTS[next_slot]
                policy = "FSM_REQUEST_MISSING_SLOT" if not is_correction else "FSM_SLOT_UPDATED_CONTINUE"
            else:
                # All slots valid & filled -> run pre-confirmation READ/POLICY check tool!
                if wf == "exam_deferral_request":
                    elig = self.tools.check_deferral_eligibility(
                        student_id=self.state.slots["student_id"],
                        course_code=self.state.slots["course_code"],
                        exam_date=self.state.slots["exam_date"],
                        reason_category=self.state.slots["reason_category"],
                        has_supporting_doc=self.state.slots["has_supporting_doc"],
                        session_id=self.state.session_id,
                    )
                    tool_calls.append({"tool": "check_deferral_eligibility", "status": elig.status, "data": elig.data})
                    if not elig.ok:
                        self.state.reset()
                        resp = f"{elig.error}\nNo deferral request was created. You may ask me about the attendance or deferral policy."
                        policy = "TOOL_POLICY_BLOCKED_RECOVERY"
                    else:
                        self.state.pending_eligibility_token = elig.data["eligibility_token"]
                        self.state.fsm_state = "AWAITING_CONFIRMATION"
                        resp = self.controller.build_confirmation_summary(
                            wf, self.state.slots, extra_note=f"Eligible ({elig.data['attendance_pct']}% attendance, {elig.data['prior_deferrals_this_term']}/2 prior deferrals). {elig.data['note']}"
                        )
                        policy = "FSM_AWAIT_CONFIRMATION_AFTER_ELIGIBILITY"
                else:
                    dup_chk = self.tools.create_maintenance_ticket(
                        student_id=self.state.slots["student_id"],
                        hostel_block=self.state.slots["hostel_block"],
                        room_number=self.state.slots["room_number"],
                        issue_category=self.state.slots["issue_category"],
                        urgency=self.state.slots["urgency"],
                        description=self.state.slots["description"],
                        confirmed=False,
                        check_only=True,
                        session_id=self.state.session_id,
                    )
                    tool_calls.append({"tool": "create_maintenance_ticket(check_only)", "status": dup_chk.status, "data": dup_chk.data})
                    if not dup_chk.ok:
                        self.state.reset()
                        resp = f"{dup_chk.error}\nPlease check your existing ticket status instead."
                        policy = "TOOL_DUPLICATE_BLOCKED_RECOVERY"
                    else:
                        self.state.fsm_state = "AWAITING_CONFIRMATION"
                        resp = self.controller.build_confirmation_summary(
                            wf, self.state.slots, extra_note=f"No duplicate ticket found. Expected response SLA: {dup_chk.data['sla_response']} [DOC-02]."
                        )
                        policy = "FSM_AWAIT_CONFIRMATION_AFTER_DUPCHECK"

            log = TurnLog(
                self.state.turn_count, user_input, intent, prior_state, self.state.fsm_state,
                self.state.active_workflow, dict(self.state.slots), rejected_slots, policy, tool_calls, citations, resp,
                round((time.perf_counter() - t0) * 1000, 2),
            )
            self.state.logs.append(log)
            return log

        # Graceful conversational fallback
        resp = (
            "I am **UniAssist**, your University Student Services assistant. I can help you:\n"
            "- Answer university policy questions (exams, attendance, refunds, scholarships, library, Wi-Fi, transcripts)\n"
            "- Submit an **exam deferral request**\n"
            "- Lodge a **hostel maintenance ticket**\n"
            "- Check the **status** of an existing ticket/request (`TKT-YYYY-NNNN` or `DEF-YYYY-NNNN`)"
        )
        log = TurnLog(
            self.state.turn_count, user_input, intent, prior_state, self.state.fsm_state,
            self.state.active_workflow, dict(self.state.slots), {}, "FALLBACK_GREETING_OR_HELP", [], [], resp,
            round((time.perf_counter() - t0) * 1000, 2),
        )
        self.state.logs.append(log)
        return log
