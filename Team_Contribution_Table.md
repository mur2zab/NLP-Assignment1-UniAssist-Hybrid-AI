# Team Member Contribution Table (Checklist Item 10)

> **Instructions for the Team:** Replace all `[FILL IN]` placeholders below with your actual team details, registration numbers, and verified contributions before zipping the final submission. The contribution percentages **must sum to exactly 100%**.

| S. No. | Team Member Name | Registration Number | Assigned Tasks | Specific Contributions | Contribution (%) |
|---:|---|---|---|---|---:|
| 1 | `[FILL IN - Member 1 Name]` | `[FILL IN - Reg No]` | Task 1 (Domain Workflow & Architecture), Integration Lead | Domain selection (University Student Services), 10-document corpus curation, synthetic CSV/SQLite datasets, hybrid architecture diagram, 10 frozen multi-turn scenarios, final repo/notebook packaging | `25%` |
| 2 | `[FILL IN - Member 2 Name]` | `[FILL IN - Reg No]` | Task 2 (Deterministic Dialogue Controller & LLM Fallback) | FSM/policy state machine (`dialogue_controller.py`), slot validation rules, slot carry-over & correction handling, interruption/resume logic, 3 annotated multi-turn traces | `25%` |
| 3 | `[FILL IN - Member 3 Name]` | `[FILL IN - Reg No]` | Task 3 (Conversational RAG, Memory & Grounding) | Hybrid TF-IDF + BM25 + SVD retrieval engine (`rag_engine.py`), chunk provenance, bounded memory query rewriter, 15-query grounded QA evaluation, 5 contextual follow-ups, memory/RAG ablation | `25%` |
| 4 | `[FILL IN - Member 4 Name]` | `[FILL IN - Reg No]` | Task 4 (Agentic Tools & Safety) + Task 5 (Evaluation & Error Analysis) | 5 input-validated local tools (`tools.py`), dependent 2-step deferral chain, confirmation gate, idempotency & audit log, 6 adverse/security tests, 3-config ablation harness (`evaluator.py`), error analysis & PDF report | `25%` |
| **Total** | | | **All Tasks (1–5)** | **Unified Hybrid Conversational AI Assistant (`UniAssist`)** | **100%** |

### Supporting Evidence Mapping
- **Code Modules:** `src/llm_adapter.py`, `src/rag_engine.py`, `src/tools.py`, `src/dialogue_controller.py`, `src/assistant.py`, `src/evaluator.py`
- **Datasets & Fixtures:** `data/corpus/`, `data/students.csv`, `data/courses.csv`, `data/existing_tickets.csv`, `data/uniassist.db`, `data/scenarios_10.json`, `data/qa_15_questions.json`, `data/contextual_followups_5.json`
- **Execution Proofs:** `notebooks/UniAssist_Hybrid_Conversational_AI_Assignment1.ipynb`, `reports/UniAssist_Hybrid_Conversational_AI_Assignment1.pdf`, `artifacts/task_logs/`, `artifacts/screenshots/` *(insert real Remote Lab screenshots)*
