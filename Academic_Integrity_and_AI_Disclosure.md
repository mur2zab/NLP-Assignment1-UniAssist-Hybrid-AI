# Academic Integrity & Generative AI Disclosure

## 1. Use of Generative AI Assistance
In accordance with the assignment's academic-integrity policy, meaningful use of generative AI assistance is disclosed below:

- **Tools Used:** AI coding assistant (for scaffolding, code structuring, documentation formatting, and debugging assistance).
- **Parts Assisted:**
  - Initial modular architecture layout (`src/` package structure and `config.json`)
  - Boilerplate generation for synthetic university policy documents (`data/corpus/`), CSV/SQLite builder (`data/build_datasets.py`), and plotting utilities
  - Refactoring the hybrid retrieval scoring pipeline and matplotlib visualization code
- **Group Verification, Adaptation & Testing Required Before Submission:**
  - Every team member must review, run, understand, and be prepared to explain and defend all code modules, formulas (TF-IDF, BM25, TruncatedSVD cosine similarity), FSM transitions, and tool-safety checks.
  - Execute the notebook inside the designated **Remote Lab** and verify all printed metrics, scenario transcripts, and audit logs against fresh execution.
  - Do **not** submit fabricated screenshots or unverified claims.

## 2. Open-Source Libraries & References
1. **NumPy** (`numpy`): Numerical array operations for scoring matrices.
2. **pandas** (`pandas`): Tabular data inspection and evaluation summaries.
3. **scikit-learn** (`scikit-learn`): `TfidfVectorizer`, `TruncatedSVD`, and `cosine_similarity` for lexical and LSA-based dense semantic retrieval.
4. **Matplotlib** (`matplotlib`): Architecture diagram and quantitative ablation charts.
5. **SQLite3** (Python standard library): Local transactional workflow database, audit log, and idempotency registry.
6. **Jupyter / nbconvert** (`jupyter`, `nbconvert`, `nbformat`, `ipykernel`): Executable notebook authoring and HTML/PDF export.
7. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
8. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
9. Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023.
10. OWASP Foundation (2025). *OWASP Top 10 for Large Language Model Applications — LLM01: Prompt Injection*.
