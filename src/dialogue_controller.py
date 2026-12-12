"""Deterministic FSM / Policy-Based Dialogue Controller for UniAssist.

Explicitly governs two bounded service workflows:
  1. exam_deferral_request
  2. hostel_maintenance_ticket

States:
  IDLE -> COLLECTING_SLOTS -> CHECKING_POLICY -> AWAITING_CONFIRMATION -> EXECUTING -> COMPLETED
                                                                      \\-> CANCELLED
  (Supports interruption to policy_info_query / request_status_lookup while preserving paused workflow slots.)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

WORKFLOW_SLOTS: dict[str, list[str]] = {
    "exam_deferral_request": [
        "student_id",
        "course_code",
        "exam_date",
        "reason_category",
        "has_supporting_doc",
    ],
    "hostel_maintenance_ticket": [
        "student_id",
        "hostel_block",
        "room_number",
        "issue_category",
        "urgency",
        "description",
    ],
}

SLOT_PROMPTS: dict[str, str] = {
    "student_id": "Please provide your **Student ID** (format: `STU####`, e.g., `STU1001`).",
    "course_code": "Which **course code** do you want to defer (e.g., `CS301`)?",
    "exam_date": "What is the scheduled **exam date** (format: `YYYY-MM-DD`)?",
    "reason_category": "What is the **reason category** (`medical`, `family_emergency`, or `official_representation`)?",
    "has_supporting_doc": "Do you have valid **supporting documentation** ready (`yes` or `no`)?",
    "hostel_block": "Which **hostel block** is this for (`A`, `B`, `C`, or `D`)?",
    "room_number": "What is your **room number** (`100`–`499`)?",
    "issue_category": "What is the **issue category** (`electrical`, `plumbing`, `wifi`, or `furniture`)?",
    "urgency": "What is the **urgency level** (`low`, `medium`, or `high`)?",
    "description": "Please provide a brief **description** of the issue (at least 8 characters).",
}


def validate_slot(slot_name: str, value: Any) -> tuple[bool, Any, str | None]:
    """Deterministic validation gate preventing invalid LLM-extracted slot values from corrupting state."""
    if value is None:
        return False, None, f"{slot_name} cannot be empty."
    s = str(value).strip()

    if slot_name == "student_id":
        su = s.upper()
        if re.match(r"^STU\d{4}$", su):
            return True, su, None
        return False, None, f"Invalid student_id '{s}'. Expected format `STU####` (e.g., `STU1001`)."

    if slot_name == "course_code":
        su = s.upper()
        if re.match(r"^[A-Z]{2,4}\d{3}$", su):
            return True, su, None
        return False, None, f"Invalid course_code '{s}'. Expected format like `CS301`."

    if slot_name == "exam_date":
        if re.match(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$", s):
            return True, s, None
        return False, None, f"Invalid exam_date '{s}'. Expected `YYYY-MM-DD`."

    if slot_name == "reason_category":
        sl = s.lower()
        if sl in {"medical", "family_emergency", "official_representation"}:
            return True, sl, None
        return False, None, f"Invalid reason_category '{s}'. Allowed: medical, family_emergency, official_representation."

    if slot_name == "has_supporting_doc":
        sl = s.lower()
        if sl in {"yes", "no"}:
            return True, sl, None
        return False, None, f"Invalid has_supporting_doc '{s}'. Allowed: yes, no."

    if slot_name == "hostel_block":
        su = s.upper()
        if su in {"A", "B", "C", "D"}:
            return True, su, None
        return False, None, f"Invalid hostel_block '{s}'. Allowed: A, B, C, D."

    if slot_name == "room_number":
        if s.isdigit() and 100 <= int(s) <= 499:
            return True, s, None
        return False, None, f"Invalid room_number '{s}'. Must be a number between 100 and 499."

    if slot_name == "issue_category":
        sl = s.lower()
        if sl in {"electrical", "plumbing", "wifi", "furniture"}:
            return True, sl, None
        return False, None, f"Invalid issue_category '{s}'. Allowed: electrical, plumbing, wifi, furniture."

    if slot_name == "urgency":
        sl = s.lower()
        if sl in {"low", "medium", "high"}:
            return True, sl, None
        return False, None, f"Invalid urgency '{s}'. Allowed: low, medium, high."

    if slot_name == "description":
        if len(s) >= 8:
            return True, s, None
        return False, None, f"Description too short ('{s}'). Please provide at least 8 characters."

    if slot_name == "ticket_id":
        su = s.upper()
        if re.match(r"^(TKT|DEF)-\d{4}-\d{4}$", su):
            return True, su, None
        return False, None, f"Invalid ticket_id '{s}'. Expected `TKT-YYYY-NNNN` or `DEF-YYYY-NNNN`."

    return True, s, None


@dataclass
class TurnLog:
    turn_number: int
    user_input: str
    detected_intent: str
    prior_state: str
    updated_state: str
    active_workflow: str | None
    filled_slots: dict[str, Any]
    rejected_slots: dict[str, str]
    policy_chosen: str
    tool_calls: list[dict[str, Any]]
    citations: list[str]
    assistant_response: str
    latency_ms: float = 0.0


@dataclass
class DialogueState:
    session_id: str = "default"
    fsm_state: str = "IDLE"
    active_workflow: str | None = None
    slots: dict[str, Any] = field(default_factory=dict)
    pending_eligibility_token: str | None = None
    paused_workflow: dict[str, Any] | None = None
    invalid_attempts: int = 0
    turn_count: int = 0
    logs: list[TurnLog] = field(default_factory=list)

    def reset(self) -> None:
        self.fsm_state = "IDLE"
        self.active_workflow = None
        self.slots.clear()
        self.pending_eligibility_token = None
        self.paused_workflow = None
        self.invalid_attempts = 0


class DeterministicDialogueController:
    """Manages state transitions, validated slot updates, corrections, and interruptions."""

    def __init__(self, max_invalid_attempts: int = 3):
        self.max_invalid_attempts = max_invalid_attempts

    def get_missing_slots(self, workflow: str, slots: dict[str, Any]) -> list[str]:
        required = WORKFLOW_SLOTS.get(workflow, [])
        return [s for s in required if s not in slots or slots[s] in (None, "")]

    def apply_candidate_slots(
        self,
        workflow: str,
        state: DialogueState,
        candidate_slots: dict[str, Any],
        allow_overwrite: bool = True,
    ) -> tuple[list[str], dict[str, str]]:
        """Validate candidate slots before writing to DialogueState."""
        allowed = set(WORKFLOW_SLOTS.get(workflow, []))
        updated: list[str] = []
        rejected: dict[str, str] = {}

        for k, v in candidate_slots.items():
            if k not in allowed:
                continue
            if not allow_overwrite and k in state.slots:
                continue
            ok, norm_val, err = validate_slot(k, v)
            if ok:
                if state.slots.get(k) != norm_val:
                    state.slots[k] = norm_val
                    updated.append(k)
            else:
                rejected[k] = err or "Invalid value"

        return updated, rejected

    def build_confirmation_summary(self, workflow: str, slots: dict[str, Any], extra_note: str = "") -> str:
        lines = [f"Please confirm the following details for **{workflow.replace('_', ' ')}**:"]
        for s in WORKFLOW_SLOTS.get(workflow, []):
            lines.append(f"- `{s}`: **{slots.get(s, 'N/A')}**")
        if extra_note:
            lines.append(f"\n*Policy check:* {extra_note}")
        lines.append("\nReply **yes/confirm** to submit, **change ...** to correct any field, or **cancel** to abort.")
        return "\n".join(lines)

    def pause_active_workflow(self, state: DialogueState) -> None:
        if state.active_workflow and state.fsm_state in ("COLLECTING_SLOTS", "AWAITING_CONFIRMATION"):
            state.paused_workflow = {
                "active_workflow": state.active_workflow,
                "fsm_state": state.fsm_state,
                "slots": dict(state.slots),
                "pending_eligibility_token": state.pending_eligibility_token,
            }

    def restore_paused_workflow(self, state: DialogueState) -> bool:
        if not state.paused_workflow:
            return False
        pw = state.paused_workflow
        state.active_workflow = pw["active_workflow"]
        state.fsm_state = pw["fsm_state"]
        state.slots = dict(pw["slots"])
        state.pending_eligibility_token = pw["pending_eligibility_token"]
        state.paused_workflow = None
        return True
