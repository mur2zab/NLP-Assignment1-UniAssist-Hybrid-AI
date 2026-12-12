# Final Submission Checklist Audit (Items 1–10)

This table tracks every mandatory item from the **FINAL SUBMISSION CHECKLIST** transparently.

| # | Checklist Item | Status | Artifact Location / Action Required |
|---:|---|---|---|
| 1 | Complete Python Notebook (`.ipynb`) — fully executed, Tasks 1–5 with outputs, explanations, justifications, observations, inferences | **DONE (verify in Remote Lab)** | `notebooks/UniAssist_Hybrid_Conversational_AI_Assignment1.ipynb` |
| 2 | PDF Report — exported PDF version of the complete executed notebook | **DONE (re-export if modified in Remote Lab)** | `reports/UniAssist_Hybrid_Conversational_AI_Assignment1.pdf` |
| 3 | Dataset & Supporting Files — corpus, CSV/JSON/SQLite datasets, sample inputs, config | **DONE** | `data/` + `config.json` |
| 4 | Implementation Evidence — full-screen screenshots proving execution in the **designated Remote Lab** | **MANUAL STEP REQUIRED** | Place real Remote Lab full-screen screenshots in `artifacts/screenshots/` before final ZIP upload. *(Local screenshots are NOT valid proof of Remote Lab execution.)* |
| 5 | Agentic AI Execution Proof — tool calls, dependent chain trace, confirmation gate, idempotency, audit log, injection defense, retry/timeout recovery | **DONE** | Notebook Task 4 + `artifacts/task_logs/tool_adverse_tests.json` & `audit_log.json` |
| 6 | Evaluation Evidence — 10 scenarios, 3-config ablation, metrics, comparative charts, 5-case error analysis | **DONE** | Notebook Task 5 + `artifacts/task_logs/ablation_results.json` + `artifacts/*.png` |
| 7 | Explanations & Justifications — models, algorithms, prompts, retrieval, FSM, tool safety | **DONE** | Markdown narrative inside every Task (1–5) of the notebook |
| 8 | Final Analysis — task-wise inferences, limitations, possible improvements, conclusions, references | **DONE** | Notebook Task 1–5 inferences + Final Conclusion + References |
| 9 | Reproducibility — `requirements.txt`, `README.md`, `config.json`, zero API keys/passwords | **DONE** | Verified clean repo with `.gitignore` excluding `.env`/keys |
| 10 | Team Member Contribution Table (totalling 100%) | **TEMPLATE READY — FILL IN** | Edit `[FILL IN]` placeholders in `Team_Contribution_Table.md` |

## Important Naming Note
- The Final Submission Checklist specifies: `GroupName_RegisterNumber_Firstname_NLP_Assignment1_PS1.zip`
- The Problem Statement header reads: `PROBLEM STATEMENT 2`
- **Action:** Confirm with your instructor whether to keep `_PS1` literally or rename to `_PS2`, and replace `GroupName_RegisterNumber_Firstname` with your real team details before uploading.
