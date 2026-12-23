# Design Decisions

This file explains the main technical choices made in the **Intelligent College Helpdesk Assistant**, the alternatives considered, and the real bugs found during testing.

---

## 1. Why TF-IDF Was Chosen
- College FAQs are a small, domain-specific dataset (**72 entries**).
- TF-IDF works well here because it gives high weight to specific college words (like `scholarship`, `hostel`, `revaluation`) and low weight to common words (like `college`, `student`).
- It runs in milliseconds on any laptop, needs **zero paid APIs**, and every score can be explained clearly in an interview.

## 2. Why Character-Level TF-IDF Was Added
- Students frequently make spelling mistakes (`attndce`, `scholership`, `facilties`) or use partial words.
- Word-only TF-IDF drops sharply when a word is misspelled. Character n-grams (`char_wb`, lengths 3–5) match overlapping letter patterns inside words.
- **Measured proof (same 60-query test set, `τ = 0.38`):**

| Model | Overall Accuracy | Top-1 | Top-3 | Spelling Acc | OOS Recall | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Word TF-IDF only (`1.0 / 0.0`) | 85.0% | 82.5% | 82.5% | 90.0% | 90.0% | 0.825 |
| Character TF-IDF only (`0.0 / 1.0`) | 90.0% | 87.5% | 90.0% | 100.0% | 95.0% | 0.887 |
| **Combined TF-IDF (`0.65 / 0.35`)** | **90.0%** | **85.0%** | **87.5%** | **100.0%** | **100.0%** | **0.863** |

Combining both beat either representation alone on overall accuracy, Top-1 accuracy, out-of-scope recall, and MRR.

## 3. Why Cosine Similarity Was Chosen
- Student queries and FAQ texts have different lengths.
- Cosine similarity compares the angle (direction) between two TF-IDF vectors rather than raw length, returning a clean score between `0.00` and `1.00`.

## 4. Why a Confidence Threshold (`τ = 0.38`) Is Needed
- Without a threshold, TF-IDF always picks *some* FAQ—even for `"book a flight ticket"`.
- From the threshold sweep saved in `results/evaluation_results.json`:
  - At `τ = 0.20`, false acceptance rate (**FAR**) is **15.0%** (3 of 20 unrelated questions wrongly answered).
  - At **`τ = 0.38`**, **FAR drops to 0.0%** (20 of 20 unrelated questions rejected) while keeping **91.7%** overall accuracy and only **10.0%** false rejections (`FRR`).
  - Above `0.40`, false rejections (**FRR**) climb quickly (`22.5%` at `0.45`, `40.0%` at `0.50`, `55.0%` at `0.60`).

## 5. Why a Fallback Response Is Used
- Returning a wrong fee, policy, or rule is worse than admitting the bot does not know.
- Whenever a score falls below `τ`, fails a topic/entity check (e.g., asking for M.Tech tuition fees when only B.Tech fees exist), or asks about an unrelated topic (weather, flight booking, stock prices), the system returns a clear fallback message.

## 6. Alternatives Considered
- **Hardcoded keyword matching:** Rejected because it fails on paraphrases, typos, and out-of-scope checks.
- **Paid LLM-only chatbot (OpenAI / Groq):** Rejected as the primary engine because it adds API key dependencies, costs, and hallucination risk. An optional Groq rephrasing hook exists in `engine.py`, disabled by default.
- **Sentence Transformers (`all-MiniLM-L6-v2`):** Strong candidate for future improvement on heavy paraphrases (like *therapist* vs. *mental health counselor*), skipped here to keep dependencies lightweight and fast on CPU.

## 7. Real Bugs Found & Fixed During Testing
1. **Weather false match (`"what about the whether in college?"`):** `weather` was being spell-corrected to `water`, and `whether college` matched `ADM004` (tuition fee, `0.46`). Fixed by adding weather/typo variants to `PROTECTED_TOKENS` in `preprocessing.py` and an off-topic weather/news guard in `engine.py`.
2. **Short follow-up dropped (`"what is the admisson process"` → `"b.tech"`):** `_apply_followup()` only handled prefix follow-ups like `"what about ..."`. Fixed so short replies (`b.tech`, `m.tech`, `mba`, `hostel`, `tuition`, etc.) inherit the topic from `last_query`. Now Turn 2 returns `ADM001` (`0.649`).
3. **Exam marks false rejection (`"Where can I find my exam marks?"`):** The physical-location guard exempted `result`/`results` but missed `mark`/`marks`/`grade`/`grades`/`score`/`scores`/`cgpa`/`sgpa`. Adding them fixed it (`EXM007`, `0.472`).
