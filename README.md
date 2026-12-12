# UniAssist — Hybrid Conversational AI Assistant (NLP Assignment 1, Problem Statement 2)

**State-Aware Dialogue Management + Conversational RAG + Bounded Agentic Tool Execution**  
Domain: **University Student Services Desk** (`UniAssist`)

> **Important Academic & Submission Notice:**  
> Before final upload, team members **must**:
> 1. Re-execute `notebooks/UniAssist_Hybrid_Conversational_AI_Assignment1.ipynb` inside the **designated Remote Lab environment** and save full-screen Remote Lab screenshots into `artifacts/screenshots/`.
> 2. Fill in real team names, registration numbers, and verified contributions in `Team_Contribution_Table.md` (must sum to 100%).
> 3. Review `Academic_Integrity_and_AI_Disclosure.md` and customize disclosures for the actual tools used.
> 4. Verify the required ZIP naming convention with your course instructor (`GroupName_RegisterNumber_Firstname_NLP_Assignment1_PS1.zip` vs `PS2` — note the checklist states `PS1` while the problem statement header reads `PROBLEM STATEMENT 2`).

## Quick Start (Reproducibility)

```bash
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Rebuild synthetic datasets & SQLite DB (optional — already included)
python data/build_datasets.py

# 2. Run the full notebook end-to-end
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/UniAssist_Hybrid_Conversational_AI_Assignment1.ipynb

# 3. Export notebook to HTML (and print to PDF via browser/wkhtmltopdf/Chrome)
jupyter nbconvert --to html \
  notebooks/UniAssist_Hybrid_Conversational_AI_Assignment1.ipynb \
  --output ../reports/UniAssist_Hybrid_Conversational_AI_Assignment1.html
```

## Optional Live LLM Backend (No Keys Committed)

By default, `config.json` uses `"llm_backend": "local_structured_fallback"` so the notebook runs deterministically offline in restricted Remote Lab environments without external API keys. To attach an OpenAI-compatible or local Ollama server, set environment variables (never commit secrets):

```bash
export UNIASSIST_LLM_BASE_URL="http://localhost:11434/v1"
export UNIASSIST_LLM_MODEL="llama3.2:3b"
export UNIASSIST_LLM_API_KEY="ollama"   # dummy string for local Ollama
```

## Repository Structure

| Path | Description |
|---|---|
| `notebooks/UniAssist_Hybrid_Conversational_AI_Assignment1.ipynb` | Complete executed notebook covering Tasks 1–5 |
| `reports/UniAssist_Hybrid_Conversational_AI_Assignment1.pdf` | PDF export of the executed notebook |
| `data/corpus/` | 10 domain policy & FAQ documents (incl. quarantined prompt-injection test fixture) |
| `data/students.csv`, `data/courses.csv`, `data/existing_tickets.csv` | Synthetic local structured datasets (zero real PII) |
| `data/uniassist.db` | Local SQLite database with workflow, audit log, and idempotency tables |
| `data/scenarios_10.json` | 10 frozen multi-turn evaluation scenarios (≥4 turns each) |
| `data/qa_15_questions.json` | 15 RAG QA questions (incl. unanswerable refusal tests) |
| `data/contextual_followups_5.json` | 5 contextual follow-up chains (pronouns/omitted entities) |
| `src/llm_adapter.py` | Pluggable LLM interface with transparent local fallback |
| `src/rag_engine.py` | Hybrid TF-IDF + BM25 + SVD dense retrieval, bounded memory, query rewriting, citations |
| `src/tools.py` | 4 validated local tools, dependent chain, confirmation/idempotency/audit, injection defense |
| `src/dialogue_controller.py` | Deterministic FSM dialogue controller, slot validation, correction, interruption/resume |
| `src/assistant.py` | Unified `HybridAssistant` orchestrator |
| `src/evaluator.py` | 3-configuration ablation (`rules_only`, `llm_centric`, `hybrid_full`) and metrics |
| `artifacts/` | Diagrams, charts, exported JSON/CSV logs, and `screenshots/` folder for Remote Lab proofs |
| `Team_Contribution_Table.md` | Contribution template (sums to 100%) |
| `Academic_Integrity_and_AI_Disclosure.md` | Honest disclosure template & references |
| `Submission_Checklist_Status.md` | Checklist 1–10 audit matrix |
