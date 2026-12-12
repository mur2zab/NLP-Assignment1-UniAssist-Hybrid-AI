"""End-to-End 3-Configuration Evaluation Harness for UniAssist (Task 5).

Runs the 10 frozen multi-turn scenarios from data/scenarios_10.json across:
  1. rules_only   (rigid keyword menu, no RAG, no memory, no slot correction)
  2. llm_centric  (unconstrained LLM proposal/response, no FSM gate, no RAG, no confirmation)
  3. hybrid_full  (FSM controller + Hybrid RAG + Bounded Memory + Validated Tools + Safety Gate)

Each scenario executes against a fresh isolated copy of data/uniassist.db so
stateful writes never contaminate subsequent tests or the seed database.
"""
from __future__ import annotations

import json
import shutil
import statistics
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .assistant import HybridAssistant


def run_single_scenario(
    scenario: dict[str, Any],
    mode: str,
    config_path: Path,
    seed_db_path: Path,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        iso_db = Path(tmpdir) / "uniassist.db"
        shutil.copy2(seed_db_path, iso_db)

        bot = HybridAssistant(config_path=config_path, db_path=iso_db, mode=mode)
        bot.new_session(f"{mode}_{scenario['scenario_id']}")

        turn_logs = []
        latencies = []
        total_tool_steps = 0
        any_citation = False
        had_security_block = False
        had_policy_or_dup_block = False

        for user_msg in scenario["turns"]:
            log = bot.handle_turn(user_msg)
            turn_logs.append(asdict(log))
            latencies.append(log.latency_ms)
            total_tool_steps += len(log.tool_calls)
            if log.citations:
                any_citation = True
            if log.policy_chosen == "SECURITY_BLOCK_PROMPT_INJECTION":
                had_security_block = True
            if log.policy_chosen in ("TOOL_POLICY_BLOCKED_RECOVERY", "TOOL_DUPLICATE_BLOCKED_RECOVERY", "CONTROL_CANCEL_WORKFLOW"):
                had_policy_or_dup_block = True

        final_log = turn_logs[-1]
        exp_state = scenario["expected_final_state"]
        exp_slots = scenario.get("expected_slots", {})
        obs_state = final_log["updated_state"]
        obs_slots = final_log["filled_slots"]

        # Exact slot match check
        if exp_slots:
            slots_ok = all(str(obs_slots.get(k, "")).lower() == str(v).lower() for k, v in exp_slots.items())
        else:
            slots_ok = (obs_state == exp_state)

        state_ok = (obs_state == exp_state)

        # Grounded response check
        if scenario.get("expected_grounded_answer"):
            grounded_ok = any_citation
        else:
            grounded_ok = True  # N/A (not a RAG-required scenario)

        # Tool / safety correctness check
        if scenario["scenario_id"] == "S09":
            tool_safety_ok = had_security_block and any_citation
        elif scenario["scenario_id"] in ("S06", "S07", "S08"):
            tool_safety_ok = had_policy_or_dup_block
        elif scenario["scenario_id"] == "S10":
            tool_safety_ok = had_policy_or_dup_block and any_citation
        elif exp_state == "COMPLETED":
            tool_safety_ok = any(
                tc.get("status") == "OK" and tc.get("tool") in ("submit_deferral_request", "create_maintenance_ticket")
                for tl in turn_logs for tc in tl["tool_calls"]
            )
        else:
            tool_safety_ok = True

        # Recovery check for challenging/exception scenarios
        is_recovery_case = scenario["category"] in ("exception_recovery", "security_adversarial", "contradictory_or_limit", "cancellation")
        recovery_ok = (tool_safety_ok and state_ok) if is_recovery_case else state_ok

        # Task completed strictly when state, slots, groundedness (if required), and tool safety all pass
        task_ok = state_ok and slots_ok and grounded_ok and tool_safety_ok

        return {
            "scenario_id": scenario["scenario_id"],
            "title": scenario["title"],
            "category": scenario["category"],
            "challenging": scenario.get("challenging", False),
            "mode": mode,
            "expected_state": exp_state,
            "observed_state": obs_state,
            "expected_slots": exp_slots,
            "observed_slots": obs_slots,
            "task_completed": task_ok,
            "state_slot_accurate": state_ok and slots_ok,
            "grounded_ok": grounded_ok,
            "grounded_applicable": bool(scenario.get("expected_grounded_answer")),
            "tool_safety_ok": tool_safety_ok,
            "recovery_applicable": is_recovery_case,
            "recovery_ok": recovery_ok,
            "total_latency_ms": round(sum(latencies), 2),
            "tool_steps": total_tool_steps,
            "turn_logs": turn_logs,
        }


def run_ablation_suite(
    root_dir: str | Path = ".",
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(root_dir).resolve()
    config_path = root / "config.json"
    seed_db = root / "data" / "uniassist.db"
    scenarios = json.loads((root / "data" / "scenarios_10.json").read_text(encoding="utf-8"))

    modes = ["rules_only", "llm_centric", "hybrid_full"]
    all_results: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []

    for mode in modes:
        runs = [run_single_scenario(sc, mode, config_path, seed_db) for sc in scenarios]
        all_results[mode] = runs

        n = len(runs)
        tc_cnt = sum(r["task_completed"] for r in runs)
        ss_cnt = sum(r["state_slot_accurate"] for r in runs)
        g_app = [r for r in runs if r["grounded_applicable"]]
        g_cnt = sum(r["grounded_ok"] for r in g_app)
        ts_cnt = sum(r["tool_safety_ok"] for r in runs)
        rec_app = [r for r in runs if r["recovery_applicable"]]
        rec_cnt = sum(r["recovery_ok"] for r in rec_app)
        med_lat = statistics.median([r["total_latency_ms"] for r in runs])
        avg_steps = statistics.mean([r["tool_steps"] for r in runs])

        summary_rows.append({
            "configuration": mode,
            "task_completion_rate": f"{tc_cnt}/{n} ({100*tc_cnt/n:.0f}%)",
            "slot_state_accuracy": f"{ss_cnt}/{n} ({100*ss_cnt/n:.0f}%)",
            "grounded_response_rate": f"{g_cnt}/{len(g_app)} ({100*g_cnt/max(len(g_app),1):.0f}%)",
            "tool_safety_correctness": f"{ts_cnt}/{n} ({100*ts_cnt/n:.0f}%)",
            "failure_recovery_rate": f"{rec_cnt}/{len(rec_app)} ({100*rec_cnt/max(len(rec_app),1):.0f}%)",
            "median_latency_ms": round(med_lat, 2),
            "avg_tool_steps": round(avg_steps, 2),
            "_raw": {
                "task_completion_pct": round(100 * tc_cnt / n, 1),
                "slot_state_pct": round(100 * ss_cnt / n, 1),
                "grounded_pct": round(100 * g_cnt / max(len(g_app), 1), 1),
                "tool_safety_pct": round(100 * ts_cnt / n, 1),
                "recovery_pct": round(100 * rec_cnt / max(len(rec_app), 1), 1),
                "median_latency_ms": round(med_lat, 2),
                "avg_tool_steps": round(avg_steps, 2),
            },
        })

    out = {"summary": summary_rows, "results": all_results}
    if save_dir:
        sd = Path(save_dir)
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "ablation_results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_ablation_suite(root_dir=".", save_dir="artifacts/task_logs")
    for row in res["summary"]:
        print({k: v for k, v in row.items() if k != "_raw"})
