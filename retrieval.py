"""TF-IDF + Cosine Similarity Retriever.

Combines two complementary Scikit-learn TF-IDF representations:
  1. Word TF-IDF      — ngram_range=(1, 2) on stemmed tokens (keywords & phrases)
  2. Character TF-IDF — char_wb ngram_range=(3, 5) (partial words & minor typos)

Each FAQ entry's score is max-pooled over its canonical question, paraphrases,
tags (weight = 1.0), and individual answer sentences (weight = answer_weight,
transformed WITHOUT refitting so primary IDF weights stay sharp).

Final similarity = word_weight * word_cosine + char_weight * char_cosine
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from knowledge_base import KBEntry
from preprocessing import PreprocessResult, TextPreprocessor

def split_answer_units(answer: str) -> List[str]:
    """Break an answer into sentences/clauses so embedded facts remain searchable."""
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+|;\s+", answer) if len(p.strip()) >= 12]

class TfidfRetriever:
    """Dual Word + Character TF-IDF retriever using cosine similarity."""

    def __init__(self, preprocessor: TextPreprocessor, answer_weight: float = 0.70):
        self.preprocessor = preprocessor
        self.answer_weight = answer_weight
        self.word_vectorizer: Optional[TfidfVectorizer] = None
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.word_matrix = None
        self.char_matrix = None
        self.answer_word_matrix = None
        self.answer_char_matrix = None
        self._doc_entry_idx: List[int] = []
        self._ans_entry_idx: List[int] = []
        self._num_entries = 0

    def fit(self, entries: List[KBEntry]) -> None:
        """Fit TF-IDF vectorizers on primary FAQ documents and transform answer units."""
        self._num_entries = len(entries)
        self._doc_entry_idx = []
        self._ans_entry_idx = []
        self.answer_word_matrix = None
        self.answer_char_matrix = None

        word_docs, char_docs = [], []
        ans_word_docs, ans_char_docs = [], []

        for idx, entry in enumerate(entries):
            for doc in entry.search_documents():
                prep = self.preprocessor.preprocess(doc, apply_spell_correction=False)
                self._doc_entry_idx.append(idx)
                word_docs.append(prep.processed_text)
                char_docs.append(prep.char_text)

            if self.answer_weight > 0.0:
                for unit in split_answer_units(entry.answer):
                    prep = self.preprocessor.preprocess(unit, apply_spell_correction=False)
                    self._ans_entry_idx.append(idx)
                    ans_word_docs.append(prep.processed_text)
                    ans_char_docs.append(prep.char_text)

        if not entries or not word_docs:
            self.word_vectorizer = None
            self.char_vectorizer = None
            return

        # 1. Word-level TF-IDF (unigrams + bigrams)
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"(?u)\b\w+\b"
        )
        self.word_matrix = self.word_vectorizer.fit_transform(word_docs)

        # 2. Character-level TF-IDF (inside word boundaries)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1
        )
        self.char_matrix = self.char_vectorizer.fit_transform(char_docs)

        # 3. Transform answer sentences WITHOUT refitting IDF weights
        if self.answer_weight > 0.0 and ans_word_docs:
            self.answer_word_matrix = self.word_vectorizer.transform(ans_word_docs)
            self.answer_char_matrix = self.char_vectorizer.transform(ans_char_docs)

    def score_all(self, prep: PreprocessResult) -> Tuple[np.ndarray, np.ndarray]:
        """Return (word_cosine_scores, char_cosine_scores) for every FAQ entry."""
        if self._num_entries == 0 or self.word_vectorizer is None or self.char_vectorizer is None:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty

        w_sims = cosine_similarity(self.word_vectorizer.transform([prep.processed_text]), self.word_matrix)[0]
        c_sims = cosine_similarity(self.char_vectorizer.transform([prep.char_text]), self.char_matrix)[0]

        word_scores = self._max_pool(w_sims, self._doc_entry_idx)
        char_scores = self._max_pool(c_sims, self._doc_entry_idx)

        if self.answer_word_matrix is not None and self.answer_char_matrix is not None:
            aw_sims = cosine_similarity(self.word_vectorizer.transform([prep.processed_text]), self.answer_word_matrix)[0]
            ac_sims = cosine_similarity(self.char_vectorizer.transform([prep.char_text]), self.answer_char_matrix)[0]
            word_scores = np.maximum(word_scores, self._max_pool(aw_sims, self._ans_entry_idx) * self.answer_weight)
            char_scores = np.maximum(char_scores, self._max_pool(ac_sims, self._ans_entry_idx) * self.answer_weight)

        return word_scores, char_scores

    def _max_pool(self, doc_scores: np.ndarray, entry_indices: List[int]) -> np.ndarray:
        """Keep the highest cosine similarity across all texts belonging to each FAQ."""
        scores = np.zeros(self._num_entries, dtype=np.float64)
        for doc_i, entry_i in enumerate(entry_indices):
            val = float(doc_scores[doc_i])
            if val > scores[entry_i]:
                scores[entry_i] = val
        return scores
