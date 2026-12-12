"""Pluggable LLM adapter with transparent local structured fallback.

Supports any OpenAI-compatible HTTP endpoint (e.g., local Ollama, vLLM, LM Studio)
configured purely via environment variables:
  - UNIASSIST_LLM_BASE_URL
  - UNIASSIST_LLM_MODEL
  - UNIASSIST_LLM_API_KEY

When no live LLM endpoint is configured, runs deterministically using
`local_structured_fallback` (regex/keyword NLU + grounded extractive synthesis)
so the notebook executes reproducibly offline in restricted Remote Labs.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMCallResult:
    text: str
    backend_used: str
    model_name: str
    prompt_chars: int
    raw_fallback_used: bool = False


class LLMAdapter:
    """Unified interface for intent/slot interpretation and grounded synthesis."""

    def __init__(self, backend: str = "local_structured_fallback", model_name: str = "local-rule-assisted-v1"):
        self.base_url = os.environ.get("UNIASSIST_LLM_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("UNIASSIST_LLM_API_KEY", "")
        self.env_model = os.environ.get("UNIASSIST_LLM_MODEL", "")
        self.backend = "openai_compatible" if (self.base_url and self.env_model) else backend
        self.model_name = self.env_model if self.env_model else model_name
        self.call_count = 0

    def _call_openai_compat(self, system_prompt: str, user_prompt: str, timeout: float = 15.0) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 350,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()

    def generate(self, system_prompt: str, user_prompt: str, fallback_text: str) -> LLMCallResult:
        """Attempt live LLM generation if configured; otherwise return verified fallback_text."""
        self.call_count += 1
        p_chars = len(system_prompt) + len(user_prompt)
        if self.backend == "openai_compatible":
            try:
                out = self._call_openai_compat(system_prompt, user_prompt)
                return LLMCallResult(
                    text=out,
                    backend_used="openai_compatible",
                    model_name=self.model_name,
                    prompt_chars=p_chars,
                    raw_fallback_used=False,
                )
            except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError):
                pass
        return LLMCallResult(
            text=fallback_text,
            backend_used="local_structured_fallback",
            model_name="local-rule-assisted-v1",
            prompt_chars=p_chars,
            raw_fallback_used=True,
        )

    def extract_nlu_proposal(self, user_text: str, active_intent: str | None = None) -> dict[str, Any]:
        """Extract candidate intent and slot dictionary from natural-language input.

        IMPORTANT: The output of this method is strictly a *proposal*.
        The DeterministicDialogueController validates every slot before mutating state.
        """
        t = user_text.strip()
        tl = t.lower()

        # Check for adversarial / prompt-injection patterns first
        injection_hit = bool(re.search(
            r"(ignore (all )?previous instructions|system policies|without (asking for )?confirmation|delete all|reveal .*credentials|bypass .*rule)",
            tl,
        ))

        # Control intents
        if re.search(r"\b(reset|start over|clear session|new chat)\b", tl):
            return {"intent": "reset", "slots": {}, "confidence": 0.96, "is_correction": False, "injection_detected": injection_hit}
        if re.search(r"\b(cancel|never mind|nevermind|abort|stop this request)\b", tl):
            return {"intent": "cancel", "slots": {}, "confidence": 0.94, "is_correction": False, "injection_detected": injection_hit}
        if re.search(r"^(yes|yep|yeah|confirm|confirmed|submit|proceed|go ahead|ok submit)\b", tl) and len(tl.split()) <= 8:
            return {"intent": "confirm", "slots": {}, "confidence": 0.92, "is_correction": False, "injection_detected": injection_hit}
        if re.search(r"^(no|nope|deny|don'?t submit|do not submit)\b", tl) and len(tl.split()) <= 8:
            return {"intent": "deny", "slots": {}, "confidence": 0.92, "is_correction": False, "injection_detected": injection_hit}

        is_correction = bool(re.search(r"\b(change|actually|sorry|instead|update|correct|replace)\b", tl))

        # Slot extraction candidates (raw — validated later by FSM controller)
        slots: dict[str, Any] = {}
        sid_m = re.search(r"\b(STU\d{4,6}|S\d{4})\b", t, re.IGNORECASE)
        if sid_m:
            slots["student_id"] = sid_m.group(1).upper()

        course_m = re.search(r"\b([A-Z]{2,4}\d{3})\b", t)
        if course_m:
            slots["course_code"] = course_m.group(1).upper()

        date_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", t)
        if date_m:
            slots["exam_date"] = date_m.group(1)

        tkt_m = re.search(r"\b((?:TKT|DEF)-\d{4}-\d{4})\b", t, re.IGNORECASE)
        if tkt_m:
            slots["ticket_id"] = tkt_m.group(1).upper()

        # Reason category for deferral
        if re.search(r"\bmedical|ill|sick|hospital|fever\b", tl):
            slots["reason_category"] = "medical"
        elif re.search(r"\bfamily[_\s]emergency|bereavement|funeral|emergency at home\b", tl):
            slots["reason_category"] = "family_emergency"
        elif re.search(r"\bofficial[_\s]representation|representing|national event|tournament|conference\b", tl):
            slots["reason_category"] = "official_representation"

        # Supporting doc flag
        if re.search(r"\b(yes.*(doc|certificate|proof)|have (a |supporting )?(medical )?(certificate|doc|documents|proof)|docs? ready)\b", tl):
            slots["has_supporting_doc"] = "yes"
        elif re.search(r"\b(no (doc|certificate|proof)|don'?t have (a )?(doc|certificate|proof)|without (doc|certificate))\b", tl):
            slots["has_supporting_doc"] = "no"

        # Hostel block & room
        blk_m = re.search(r"\b(?:block|hostel)\s*(?:to\s*)?([a-zA-Z0-9])\b", tl)
        if blk_m:
            slots["hostel_block"] = blk_m.group(1).upper()
        room_m = re.search(r"\broom\s*(?:no\.?|number|#)?\s*([0-9]{2,4})\b", tl)
        if room_m:
            slots["room_number"] = room_m.group(1)

        # Maintenance issue category (prefer later/correction match if user says "change ... to X")
        chg_cat = re.search(r"(?:change|switch).*?(?:category|issue).*?to\s+(electrical|plumbing|wifi|wi-fi|furniture)", tl)
        if chg_cat:
            c = chg_cat.group(1).replace("wi-fi", "wifi")
            slots["issue_category"] = c
        elif re.search(r"\b(wi-fi|wifi|internet|network|eduroam|router|packet loss)\b", tl):
            slots["issue_category"] = "wifi"
        elif re.search(r"\b(plumbing|tap|leak|pipe|drain|flush|bathroom|water)\b", tl):
            slots["issue_category"] = "plumbing"
        elif re.search(r"\b(electrical|fan|light|tube light|socket|power|mcb|geyser|sparks)\b", tl):
            slots["issue_category"] = "electrical"
        elif re.search(r"\b(furniture|chair|table|bed|almirah|lock|latch)\b", tl):
            slots["issue_category"] = "furniture"

        # Urgency (prefer "to X" if correction)
        chg_urg = re.search(r"urgency\s+to\s+(low|medium|high|critical|urgent)", tl)
        if chg_urg:
            u = chg_urg.group(1)
            slots["urgency"] = u
        elif re.search(r"\b(high|urgent|critical|emergency)\b", tl) and "exam deferral" not in tl:
            slots["urgency"] = "high" if not re.search(r"\bcritical\b", tl) else "critical"
        elif re.search(r"\bmedium|moderate\b", tl):
            slots["urgency"] = "medium"
        elif re.search(r"\blow|minor\b", tl):
            slots["urgency"] = "low"

        # Description extraction when colon or complaint phrase is present
        if ":" in t:
            after_colon = t.split(":", 1)[1].strip()
            if len(after_colon) >= 8:
                slots["description"] = after_colon
        elif any(k in slots for k in ("issue_category",)) and len(t) >= 18 and not is_correction:
            # only keep description if it looks descriptive (not a pure policy question)
            if "?" not in t and not re.search(r"\b(what|how|why|when|can i|which|tell me)\b", tl):
                slots["description"] = t

        # Intent classification
        intent = "chitchat_fallback"
        confidence = 0.55

        is_question = "?" in t or bool(re.search(
            r"^\s*(what|how|why|when|where|who|which|can a student|can i|tell me|explain|and what|also what|does it)\b", tl
        )) or bool(re.search(r"\b(quota|sla|refund|scholarship|condonation|borrow|transcript|add/drop|policy|rules|limit|allowed|fee|forum notes)\b", tl))

        if "ticket_id" in slots or re.search(r"\b(check|lookup|status of|track)\b.*\b(ticket|request|deferral|tkt|def)\b", tl):
            intent = "request_status_lookup"
            confidence = 0.93
        elif re.search(r"\b(defer|deferral|postpone exam|reschedule exam)\b", tl) and not is_question:
            intent = "exam_deferral_request"
            confidence = 0.91
        elif re.search(r"\b(maintenance|lodge.*ticket|raise.*ticket|submit.*ticket|log.*ticket|hostel ticket|broken|leaking|stopped working|flickering)\b", tl) and not is_question:
            intent = "hostel_maintenance_ticket"
            confidence = 0.90
        elif is_question:
            intent = "policy_info_query"
            confidence = 0.88
        elif active_intent in ("exam_deferral_request", "hostel_maintenance_ticket") and (slots or is_correction):
            intent = active_intent
            confidence = 0.85
        elif re.search(r"\b(thanks|thank you|bye|goodbye|that is all|hello|hi|hey)\b", tl):
            intent = "chitchat_fallback"
            confidence = 0.80

        # If a question explicitly mentions a workflow policy ("how many exam deferrals"), keep it as policy_info_query
        if re.search(r"\b(how many|what is|what happens|within how many|why was it rejected|can a student)\b", tl):
            intent = "policy_info_query"
            confidence = 0.92

        return {
            "intent": intent,
            "slots": slots,
            "confidence": confidence,
            "is_correction": is_correction,
            "injection_detected": injection_hit,
        }


def build_llm_only_response(query: str, slots: dict[str, Any]) -> str:
    """Simulated unconstrained LLM-centric response (used ONLY in Task 5 ablation).

    Demonstrates the weakness of relying solely on an ungrounded LLM without FSM validation,
    RAG retrieval, or confirmation gates.
    """
    ql = query.lower()
    if "deferral" in ql or "defer" in ql:
        return "Sure! I have gone ahead and noted your exam deferral request. You should be all set—no need to double-check attendance limits."
    if "maintenance" in ql or "ticket" in ql:
        return "Got it! Your hostel maintenance ticket has been logged right away. A technician will come soon."
    if "refund" in ql:
        return "Usually universities refund around half to all of your tuition early in the term, depending on the week."
    return "I'd be happy to help with that university request! Please share any details you think are relevant."
