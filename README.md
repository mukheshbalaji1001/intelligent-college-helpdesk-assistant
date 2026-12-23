# Intelligent College Helpdesk Assistant

A college helpdesk chatbot built with Python, Flask, NLTK, and Scikit-learn. It cleans student questions, fixes minor spelling mistakes, and finds matching answers from a local college FAQ file using TF-IDF and cosine similarity. When a question is too broad it asks for clarification, and when it is unrelated or missing from the knowledge base it refuses safely instead of guessing.

Assignment 1 (VIDHYA 2026–2027, Data Science & Applied AI).

## Project Structure
- `app.py` — Flask server serving the website and API routes (`/api/ask`, `/api/kb`, `/api/eval`, `/api/config`, `/api/health`).
- `static/index.html` — Single-page web interface (Ask Assistant, Knowledge Base, Evaluation, Settings, light/dark mode).
- `knowledge_base.py` — Loads, validates, saves, imports, exports, and auto-reloads FAQs from JSON or CSV.
- `preprocessing.py` — Lowercasing, short-form expansion, tokenization, typo correction, negation-aware stopword removal, synonyms, and stemming.
- `retrieval.py` — Word (1–2 gram) and character (3–5 gram) TF-IDF vectorizers with cosine similarity and max-pooling.
- `engine.py` — Safety guards, greetings, follow-up context, multi-intent splitting, threshold check (`0.38`), ambiguity margin (`0.06`), and optional Groq phrasing.
- `config.json` — Configurable threshold, weights, and `top_k`.
- `evaluate.py` — Runs the 60-query benchmark offline, threshold sweep (`0.20`–`0.60`), and Word vs Character vs Combined ablation.
- `test_system.py` — 14 automated unit and Flask API tests.
- `data/knowledge_base.json` — 76 simulated college FAQs across 6 categories.
- `data/test_queries.json` — 60 separate test queries (never added to the KB).
- `results/evaluation_results.json` — Latest saved evaluation output.
- `screenshots/` — 8 execution screenshots of the running app.
- `TECHNICAL_REPORT.md` — Full report with architecture, results, error analysis, and limitations.
- `DESIGN_DECISIONS.md` — Key choices made and real bugs found and fixed.

## Setup and Run
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## Tests and Evaluation
```bash
python -m unittest -v test_system.py
python evaluate.py
```
Latest measured results (threshold `0.38`, 76 FAQs, 60 separate test queries):
- Overall accuracy: `90.0%` (`54 / 60`)
- In-scope Top-1 / Top-3: `85.0%` / `87.5%`
- Category accuracy: `82.5%` | MRR: `0.863`
- Direct: `83.3%` (`100%` Top-3) | Paraphrase: `81.3%` | Spelling errors: `100.0%` | Ambiguous: `75.0%`
- Out-of-scope rejection: `100.0%` (`20 / 20`, `0.0%` FAR, `10.0%` FRR, `90.9%` F1)
- Automated tests: `14 / 14` passed

## Optional Groq Integration
The app runs completely offline with no API keys. Setting `GROQ_API_KEY` in your terminal enables optional natural rephrasing of verified answers (with automatic fallback models on HTTP 429). No secrets are stored in this repository.

## Simulated Dataset and AI Disclosure
- `data/knowledge_base.json` contains fictional college FAQs created only for this assignment. Do not treat its fees, placement numbers, emails, or policies as real institutional data.
- Built with open-source libraries: Python, NumPy, Pandas, Scikit-learn, NLTK, and Flask.
- AI tools assisted with code review, debugging, evaluation checks, and documentation edits. All code, tests, and numbers were run and verified locally.
