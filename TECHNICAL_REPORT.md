# Technical Report — Intelligent College Helpdesk Assistant

Assignment 1 | Data Science & Applied AI (VIDHYA 2026–2027)

## 1. Problem Statement
Colleges receive hundreds of similar student questions every day about admissions, courses, exams, placements, scholarships, and campus facilities. Manual replies are slow, and simple keyword bots fail when students use short forms (`b.tech`, `avg pkg`), spelling mistakes (`libary`, `scholorship`), paraphrases, or unrelated questions.

The goal is to build a reliable local chatbot that answers from a structured FAQ database (at least 50 FAQs across 6 categories), allows adding FAQs without changing code, understands wording variations and minor typos using TF-IDF and cosine similarity, asks for clarification when unsure, refuses unsupported questions safely, and reports honest metrics on a separate test set.

## 2. Approach and Architecture
The app uses local word and character TF-IDF with cosine similarity so answers stay grounded in the FAQ file and run in milliseconds with zero paid APIs.

Flow for every query:
1. Quick checks (`engine.py`): empty input, greetings/thanks/bye, non-English text, weather/math tasks, unsupported degrees, free-perk/blanket claims, external colleges, and private-data requests.
2. Follow-up context (`engine.py`): resolves short replies (like `b.tech` after `admission process`, or `tell me more`) using the previous query.
3. Text cleaning (`preprocessing.py`): lowercase, HTML/Unicode cleanup, short-form expansion, tokenization (keeping `75%` and `7.5`), KB-grounded typo correction with `PROTECTED_TOKENS`, negation-aware stopword removal, safe synonyms, and Porter stemming.
4. Dual TF-IDF retrieval (`retrieval.py`): word `(1, 2)` at `0.65` weight and character `char_wb (3, 5)` at `0.35` weight, fit once on FAQ questions/paraphrases/tags (`1.0`). Answer sentences are transformed without refitting (`0.70`) and max-pooled per FAQ.
5. Decision (`engine.py`): multi-intent splitting for two-part queries, threshold gate (`0.38`), ambiguity margin (`0.06`), Stage-2 topic/seat/timing/location checks, and optional Groq phrasing of already-verified facts when `GROQ_API_KEY` is set in the environment.

## 3. Dataset
- `data/knowledge_base.json`: 76 simulated/fictional college FAQs across Admissions, Academics, Placements, Scholarships, Examinations, and Campus Facilities. None of these are real institutional facts.
- `data/test_queries.json`: 60 separate test queries (6 direct, 16 paraphrase, 10 spelling errors, 8 ambiguous, 20 out-of-scope), never mixed into the KB.

## 4. Evaluation Results (`evaluate.py`, offline TF-IDF, `τ = 0.38`)

| Metric | Result |
|---|---:|
| Overall Accuracy | 90.0% (54 / 60) |
| In-Scope Top-1 Accuracy | 85.0% |
| In-Scope Top-3 Accuracy | 87.5% |
| Category Accuracy | 82.5% |
| Mean Reciprocal Rank (MRR) | 0.863 |
| Out-of-Scope Precision | 83.3% |
| Out-of-Scope Recall | 100.0% (20 / 20) |
| Out-of-Scope F1 | 90.9% |
| False Acceptance Rate (FAR) | 0.0% |
| False Rejection Rate (FRR) | 10.0% |

### Performance by Query Type
| Query Type | Count | Accuracy | Top-3 | Avg Similarity |
|---|---:|---:|---:|---:|
| Direct | 6 | 83.3% | 100.0% | 0.690 |
| Paraphrase | 16 | 81.3% | 81.3% | 0.534 |
| Spelling Error | 10 | 100.0% | 100.0% | 0.711 |
| Ambiguous | 8 | 75.0% | 75.0% | 0.451 |
| Out-of-Scope | 20 | 100.0% | 100.0% | 0.238 |

### Retrieval Ablation (Word vs Character vs Combined)
| Model | Overall | Top-1 | Top-3 | Spelling | OOS Recall | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Word TF-IDF only (`1.0 / 0.0`) | 85.0% | 82.5% | 82.5% | 90.0% | 90.0% | 0.825 |
| Character TF-IDF only (`0.0 / 1.0`) | 90.0% | 87.5% | 90.0% | 100.0% | 95.0% | 0.887 |
| Combined TF-IDF (`0.65 / 0.35`) | 90.0% | 85.0% | 87.5% | 100.0% | 100.0% | 0.863 |

### Threshold Sweep (`0.20` to `0.60`)
| Threshold | Overall Acc | OOS F1 | FAR | FRR |
|---:|---:|---:|---:|---:|
| 0.20 | 91.7% | 91.9% | 15.0% | 0.0% |
| 0.25 | 90.0% | 89.5% | 15.0% | 2.5% |
| 0.30 | 91.7% | 92.3% | 10.0% | 2.5% |
| 0.35 | 88.3% | 87.8% | 10.0% | 7.5% |
| 0.38 | 90.0% | 90.9% | 0.0% | 10.0% |
| 0.40 | 90.0% | 90.9% | 0.0% | 10.0% |
| 0.45 | 83.3% | 81.6% | 0.0% | 22.5% |
| 0.50 | 71.7% | 71.4% | 0.0% | 40.0% |
| 0.55 | 66.7% | 67.8% | 0.0% | 47.5% |
| 0.60 | 63.3% | 65.6% | 0.0% | 52.5% |

Threshold `0.38` is the lowest point where FAR reaches `0.0%` (zero unrelated questions wrongly answered) while keeping `90.0%` overall accuracy.

## 5. Error Analysis (6 Errors at `τ = 0.38`)
| ID | Type | Query | Expected | Got (Status, Sim) | Reason |
|---|---|---|---|---|---|
| T10 | paraphrase | Is a summer company training required to earn the degree? | ACA008 | ACA006 (answered, 0.432) | `company training` missed `internship`; `degree` pulled toward graduation credits. |
| T13 | paraphrase | Can I talk to a therapist or counselor privately if I feel stressed? | FAC012 | Fallback (0.302) | Low word overlap with `mental health counseling`. |
| T14 | paraphrase | How do I switch my stream from Mechanical to CSE after year one? | ADM007 | Fallback (0.336) | `switch` and `year one` missed `branch change` and `first year`. |
| T30 | ambiguous | What are the internship details? | ACA008 | Fallback (0.339) | Very short query landed just below `0.38`. |
| T32 | ambiguous | What is the policy for backlogs? | EXM005 | Fallback (0.354) | Generic word `policy` diluted cosine score below `0.38`. |
| T49 | direct | What sports and gym facilities are available? | FAC006 | SCH007 (answered, 0.369) | Sports scholarship FAQ edged out facilities FAQ; FAC006 is still in Top-3 (`100%` direct Top-3). |

## 6. Limitations and Future Improvements
- TF-IDF relies on shared words and letter patterns, so heavy paraphrases with little overlap can score below `0.38`. Adding a lightweight sentence-embedding model (such as `all-MiniLM-L6-v2`) would improve semantic recall.
- Cosine similarity is vector closeness, not a calibrated probability.
- Without a bundled general English dictionary, rare unseen words can occasionally collide with KB words (`PROTECTED_TOKENS` reduces this).
- Unverified college details (M.Tech/MBA tuition fees, seat counts, exam dates) are intentionally refused.

## 7. Disclosures
Built with Python, NumPy, Pandas, Scikit-learn, NLTK, and Flask. Zero API keys or real student data are stored in the repository. AI tools assisted with code review, debugging, evaluation checks, and documentation edits; all code, tests (`14 / 14` passing), and metrics were verified locally.
