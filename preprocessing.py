"""NLP Text Preprocessing Pipeline.

Steps performed on every query (and on every FAQ during indexing):
  1. Normalize         — Unicode NFKC, strip HTML, lowercase, expand abbreviations
  2. Tokenize          — NLTK word_tokenize (regex fallback keeps 75% and 7.5 intact)
  3. Spell correction  — KB-grounded Damerau-Levenshtein + consonant-skeleton shorthand
  4. Stop-word removal — Removes filler words while KEEPING negations & boundaries
  5. Synonyms & stem   — Maps safe student synonyms + PorterStemmer
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from nltk.tokenize import word_tokenize as nltk_word_tokenize

    _HAS_NLTK = True
except ImportError:
    _HAS_NLTK = False

# Words that flip or narrow meaning — NEVER removed as stop words.
NEGATION_AND_BOUNDARY_WORDS: Set[str] = {
    "no", "not", "nor", "never", "neither", "none", "without", "non",
    "below", "above", "under", "over", "only", "before", "after",
    "less", "more", "minimum", "maximum",
}

DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "i", "me", "my", "we", "our",
    "you", "your", "he", "she", "it", "they", "them", "this", "that", "these",
    "those", "of", "in", "on", "at", "to", "for", "with", "from", "by", "about",
    "as", "into", "if", "or", "and", "but", "so", "can", "could", "will", "would",
    "should", "may", "might", "shall", "must", "what", "which", "who", "when",
    "where", "how", "why", "please", "tell", "give", "know", "want", "wanna",
    "there", "here", "any", "some", "all", "get", "much", "many", "also",
}

# Course variants and common student shorthand normalized before tokenization.
ABBREVIATION_MAP: Dict[str, str] = {
    "b.tech": "btech", "b-tech": "btech", "b tech": "btech",
    "bt.ecth": "btech", "btecth": "btech", "b.tecth": "btech",
    "m.tech": "mtech", "m-tech": "mtech", "m tech": "mtech",
    "b.com": "bcom", "b-com": "bcom", "b com": "bcom",
    "m.com": "mcom", "m-com": "mcom", "m com": "mcom",
    "m.sc": "msc", "m-sc": "msc", "m sc": "msc",
    "b.sc": "bsc", "b-sc": "bsc", "b sc": "bsc",
    "ph.d.": "phd", "ph.d": "phd", "ph d": "phd",
    "admit card": "hall ticket", "wi-fi": "wifi", "wi fi": "wifi",
    "ai&ds": "artificial intelligence data science", "ai/ds": "artificial intelligence data science",
    "t&p": "training placement", "tnp": "training placement",
    "mid-sem": "midterm internal", "mid-term": "midterm internal",
    "end-sem": "semester final exam", "non-cs": "non cse",
    "re-test": "retest", "re-exam": "reexam",
    "don't": "do not", "can't": "cannot", "won't": "will not",
    "isn't": "is not", "aren't": "are not", "i'm": "i am",
    "what's": "what is", "where's": "where is", "how's": "how is", "it's": "it is",
    "adm": "admission", "admsn": "admission", "admisn": "admission", "admsin": "admission",
    "admsion": "admission", "admision": "admission", "admissn": "admission", "admisson": "admission",
    "admssn": "admission", "adms": "admissions",
    "yr": "year", "yrs": "years", "sem": "semester", "sems": "semesters",
    "dept": "department", "depts": "departments", "info": "information",
    "req": "required", "reqs": "requirements", "docs": "documents", "doc": "document",
    "avg": "average", "pkg": "package", "pkgs": "packages", "max": "maximum", "min": "minimum",
    "wfi": "wifi", "fess": "fees", "exm": "exam", "exms": "exams", "hll": "hall", "tcket": "ticket",
    "faciltty": "facility", "faciltiy": "facility", "facitly": "facility", "facilty": "facility",
    "clg": "college", "colge": "college", "lib": "library", "schol": "scholarship",
    "hod": "head department", "coe": "controller examinations",
    "pg": "postgraduate", "ug": "undergraduate", "pct": "percentage",
    "govt": "government", "gov": "government", "pls": "please", "plz": "please",
    "u": "you", "ur": "your", "r": "are", "whr": "where", "wher": "where",
    "hte": "the", "teh": "the", "knw": "know",
    "hrs": "hours", "ph": "phone", "gpa": "cgpa", "cs": "cse", "comp": "computer",
    "sci": "science", "mech": "mechanical", "ths": "this", "abt": "about",
    "wat": "what", "attdning": "attending", "attndce": "attendance",
    "attndnc": "attendance", "percentag": "percentage", "semested": "semester",
    "1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth",
    "6th": "sixth", "7th": "seventh", "8th": "eighth", "10th": "tenth", "12th": "twelfth",
}

# Safe informal-to-canonical word mapping (no ambiguous collisions).
CONCEPT_SYNONYMS: Dict[str, str] = {
    "firm": "company", "firms": "company",
    "hiring": "recruit", "hire": "recruit", "hired": "recruit",
    "job": "placement", "jobs": "placement", "placed": "placement",
    "salary": "package", "salaries": "package",
    "pay": "fee", "paying": "fee", "cost": "fee", "charges": "fee", "charge": "fee",
    "grant": "scholarship", "grants": "scholarship", "waiver": "scholarship",
    "waivers": "scholarship", "concession": "scholarship", "aid": "scholarship",
    "women": "female", "girl": "female", "girls": "female", "ladies": "female",
    "dorm": "hostel", "dorms": "hostel", "accommodation": "hostel",
    "gymnasium": "gym", "fitness": "gym", "shuttle": "bus",
    "commute": "transport", "transportation": "transport",
    "cafeteria": "canteen", "clinic": "health", "infirmary": "health", "doctor": "medical",
    "rechecking": "revaluation", "recheck": "revaluation", "regrade": "revaluation",
    "arrear": "backlog", "arrears": "backlog", "reappear": "backlog",
    "copying": "malpractice", "cheating": "malpractice", "cheat": "malpractice",
    "stream": "branch", "major": "branch", "withdrawal": "cancel",
    "undergrad": "undergraduate", "masters": "postgraduate",
    "paperwork": "documents", "certificates": "documents",
    "internet": "wifi", "wireless": "wifi",
    "enrolled": "admission", "enrollment": "admission", "enrol": "admission", "enroll": "admission",
    "bicycle": "bike", "scooter": "bike", "motorcycle": "bike",
}

# College acronyms + real non-KB English words that must NEVER be rewritten.
PROTECTED_TOKENS: Set[str] = {
    "btech", "mtech", "mba", "mca", "msc", "bsc", "bba", "bca", "bcom", "mcom", "phd",
    "cse", "ece", "ise", "aids", "ai", "ds", "ml", "me", "ce",
    "cgpa", "sgpa", "cbcs", "cie", "see", "usn", "pdc", "ppo", "ctc", "lpa",
    "nsp", "sc", "st", "obc", "ews", "pwd", "aicte", "naac",
    "jee", "cet", "gate", "cat", "mat", "cmat", "kmat", "pgcet",
    "lms", "wifi", "tcs", "ibm", "abb", "gpu", "iot", "cad", "cam", "nss", "icc", "cctv",
    "dbt", "sbi", "hdfc", "upi", "fee", "fees", "bus", "gym", "lab", "labs",
    "nptel", "swayam", "mooc", "sql", "id", "ev", "ac", "hr", "it", "ug", "pg",
    # Prevent false 1-edit rewrites (e.g., hotel -> hostel, charging -> changing, weather -> water)
    "hotel", "concert", "projector", "plane", "plant", "black", "metal", "dividend",
    "charging", "charge", "station", "stations", "parking", "nearest", "nearby",
    "weather", "whether", "whetehr", "wheather", "wheater", "wether", "climate", "temperature", "rain", "forecast", "humidity",
}

@dataclass
class PreprocessResult:
    """Intermediate and final outputs of each NLP step."""

    raw_text: str
    normalized_text: str
    tokens: List[str]
    corrected_tokens: List[str]
    filtered_tokens: List[str]
    stemmed_tokens: List[str]
    processed_text: str   # Input for Word TF-IDF
    char_text: str        # Input for Character TF-IDF
    corrections: List[Dict[str, str]] = field(default_factory=list)

class TextPreprocessor:
    """Explainable NLP pipeline grounded directly in the knowledge base vocabulary."""

    def __init__(
        self,
        vocabulary: Optional[Iterable[str]] = None,
        spell_correction_enabled: bool = True,
        spell_min_word_length: int = 4,
        spell_cutoff: float = 0.76,
    ):
        self.spell_correction_enabled = spell_correction_enabled
        self.spell_min_word_length = spell_min_word_length
        self.spell_cutoff = spell_cutoff
        self.stopwords = self._load_stopwords()
        self.stemmer = PorterStemmer() if _HAS_NLTK else None
        self.lemmatizer = self._load_lemmatizer()
        self.vocab: Set[str] = set()
        self.vocab_freq: Dict[str, int] = {}
        self._skeleton_map: Dict[str, List[str]] = {}
        if vocabulary:
            self.fit_vocabulary(vocabulary)

    @staticmethod
    def _load_stopwords() -> Set[str]:
        words = set(DEFAULT_STOPWORDS)
        if _HAS_NLTK:
            try:
                words |= set(nltk_stopwords.words("english"))
            except LookupError:
                pass
        return words - NEGATION_AND_BOUNDARY_WORDS

    @staticmethod
    def _load_lemmatizer():
        if not _HAS_NLTK:
            return None
        try:
            lem = WordNetLemmatizer()
            lem.lemmatize("students")
            return lem
        except LookupError:
            return None

    @staticmethod
    def _consonant_skeleton(word: str) -> str:
        """Keep first letter, drop vowels, collapse double letters (prcs -> prcs)."""
        rest = re.sub(r"[aeiou]", "", word[1:])
        return re.sub(r"(.)\1+", r"\1", word[0] + rest) if word else ""

    @staticmethod
    def _is_subsequence(short: str, full: str) -> bool:
        it = iter(full)
        return all(ch in it for ch in short)

    @staticmethod
    def _damerau_levenshtein(a: str, b: str) -> int:
        """Minimum single-character edits (insert/delete/substitute/swap)."""
        la, lb = len(a), len(b)
        dp = [[0] * (lb + 1) for _ in range(la + 1)]
        for i in range(la + 1):
            dp[i][0] = i
        for j in range(lb + 1):
            dp[0][j] = j
        for i in range(1, la + 1):
            for j in range(1, lb + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
                if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                    dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
        return dp[la][lb]

    def fit_vocabulary(self, texts: Iterable[str]) -> None:
        """Build domain spelling dictionary dynamically from the KB."""
        freq: Dict[str, int] = {}
        for text in texts:
            for tok in self.tokenize(self.normalize(text)):
                if tok.isalpha() and len(tok) >= 3:
                    freq[tok] = freq.get(tok, 0) + 1
        for word in list(CONCEPT_SYNONYMS.keys()) + list(CONCEPT_SYNONYMS.values()):
            if word.isalpha() and len(word) >= 3:
                freq.setdefault(word, 1)
        # Seed standard -ing/-ed verb forms of KB stems? Specifically ensure common
        # verb inflections like 'recruiting' are spell-correctable if 'recruit' is in KB.
        for base, variants in (
            ("recruit", ("recruiting", "recruited", "recruits")),
            ("attend", ("attending", "attended", "attendance")),
            ("apply", ("applying", "applied", "application")),
            ("register", ("registering", "registered", "registration")),
            ("download", ("downloading", "downloaded")),
            ("cancel", ("canceling", "cancelling", "cancelled")),
            ("graduate", ("graduating", "graduated", "graduation")),
        ):
            if base in freq:
                for v in variants:
                    freq.setdefault(v, 1)
        self.vocab_freq = freq
        self.vocab = set(freq.keys())

        skel_map: Dict[str, List[str]] = {}
        for word in self.vocab:
            if word.isalpha() and len(word) >= 4:
                skel_map.setdefault(self._consonant_skeleton(word), []).append(word)
        self._skeleton_map = skel_map

    def normalize(self, text: str) -> str:
        """Clean Unicode/HTML, lowercase, expand abbreviations, dedupe repeats."""
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", text).lower().strip()
        text = re.sub(r"<[^>]+>", " ", text)
        text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")

        # Expand dotted/hyphenated/multi-word forms first (e.g. B.Tech -> btech)
        for abbr, full in sorted(ABBREVIATION_MAP.items(), key=lambda kv: -len(kv[0])):
            if any(ch in abbr for ch in (".", "-", "/", "&", "'", " ")):
                text = re.sub(r"(?<!\w)" + re.escape(abbr) + r"(?!\w)", f" {full} ", text)

        # Standalone '%' (e.g., "placement %", "attendance %") means "percentage"
        # (TF-IDF word tokenizer drops bare '%', so expanding it fixes all % queries!)
        text = re.sub(r"(?<!\d)%", " percentage ", text)
        # Preserve letters, digits, %, and decimal dots (7.5 stays intact)
        text = re.sub(r"[^a-z0-9%\s.]", " ", text)
        text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        expanded = [p for tok in text.split() for p in (ABBREVIATION_MAP[tok].split() if tok in ABBREVIATION_MAP else [tok])]
        deduped: List[str] = []
        for tok in expanded:
            if not deduped or tok != deduped[-1]:
                deduped.append(tok)
        return " ".join(deduped)

    def tokenize(self, text: str) -> List[str]:
        """NLTK tokenizer with regex fallback (re-attaches % to numbers)."""
        if not text:
            return []
        if _HAS_NLTK:
            try:
                raw = [t for t in nltk_word_tokenize(text) if re.search(r"[a-z0-9%]", t)]
                merged: List[str] = []
                for tok in raw:
                    if tok == "%" and merged and re.match(r"^\d+(?:\.\d+)?$", merged[-1]):
                        merged[-1] = f"{merged[-1]}%"
                    else:
                        merged.append(tok)
                return merged
            except LookupError:
                pass
        return re.findall(r"\d+(?:\.\d+)?%?|[a-z0-9]+", text)

    def correct_token(self, token: str) -> Tuple[str, bool]:
        """Correct minor typos or vowel-dropped SMS shorthand using KB vocabulary."""
        if (
            not self.spell_correction_enabled or not self.vocab or not token.isalpha()
            or len(token) < self.spell_min_word_length or token in self.vocab
            or token in self.stopwords or token in PROTECTED_TOKENS or token in CONCEPT_SYNONYMS
        ):
            return token, False

        # Step 1: Close Damerau-Levenshtein match
        matches = difflib.get_close_matches(token, list(self.vocab), n=5, cutoff=self.spell_cutoff)
        max_edits = 1 if len(token) <= 6 else 2
        min_ratio = 0.84 if len(token) <= 5 else 0.82
        scored: List[Tuple[int, float, int, str]] = []
        for cand in matches:
            if len(token) == 4 and len(cand) < 4:
                continue  # Avoid feel -> fee
            if token.startswith(cand) and token[len(cand):] in ("or", "er", "ar", "ist", "ion", "ment", "ness"):
                continue  # Avoid projector -> project
            dist = self._damerau_levenshtein(token, cand)
            ratio = difflib.SequenceMatcher(None, token, cand).ratio()
            is_swap = dist == 1 and sorted(token) == sorted(cand) and len(token) >= 5
            if dist <= max_edits and (ratio >= min_ratio or is_swap) and cand[0] == token[0]:
                scored.append((dist, -ratio, -self.vocab_freq.get(cand, 0), cand))

        if scored:
            scored.sort()
            best = scored[0][3]
            if self.stemmer and self.stemmer.stem(token) == self.stemmer.stem(best):
                return token, False
            return best, best != token

        # Step 2: Consonant-skeleton fallback (e.g. prcs -> process, hstl -> hostel)
        skel = self._consonant_skeleton(token)
        if len(skel) >= 3:
            tok_vowels = sum(1 for ch in token if ch in "aeiou")
            cands = [
                c for c in self._skeleton_map.get(skel, [])
                if c[0] == token[0] and len(c) > len(token)
                and tok_vowels < sum(1 for ch in c if ch in "aeiou")
                and self._is_subsequence(token, c)
            ]
            if cands:
                cands.sort(key=lambda c: (-self.vocab_freq.get(c, 0), len(c) - len(token)))
                unambiguous = True
                if len(cands) > 1 and self.stemmer:
                    stems = {self.stemmer.stem(c) for c in cands[:3]}
                    if len(stems) > 1:
                        unambiguous = self.vocab_freq.get(cands[0], 0) >= 2 * max(1, self.vocab_freq.get(cands[1], 0))
                if unambiguous:
                    return cands[0], cands[0] != token

        return token, False

    def _stem(self, token: str) -> str:
        if self.lemmatizer:
            token = self.lemmatizer.lemmatize(token)
        if self.stemmer and token.isalpha() and len(token) > 3:
            return self.stemmer.stem(token)
        return token

    def preprocess(self, text: str, apply_spell_correction: bool = True) -> PreprocessResult:
        """Run the full NLP pipeline and return all intermediate outputs."""
        normalized = self.normalize(text)
        tokens = self.tokenize(normalized)

        corrected: List[str] = []
        corrections: List[Dict[str, str]] = []
        for tok in tokens:
            if apply_spell_correction:
                fixed, changed = self.correct_token(tok)
                if changed:
                    corrections.append({"original": tok, "corrected": fixed})
                corrected.append(fixed)
            else:
                corrected.append(tok)

        filtered = [t for t in corrected if t not in self.stopwords] or list(corrected)
        canonical = [CONCEPT_SYNONYMS.get(t, t) for t in filtered]
        stemmed = [self._stem(t) for t in canonical]

        return PreprocessResult(
            raw_text=text,
            normalized_text=normalized,
            tokens=tokens,
            corrected_tokens=corrected,
            filtered_tokens=filtered,
            stemmed_tokens=stemmed,
            processed_text=" ".join(stemmed),
            char_text=" ".join(corrected),
            corrections=corrections,
        )

    def backend_info(self) -> Dict[str, Any]:
        return {
            "nltk_available": _HAS_NLTK,
            "stemmer": "PorterStemmer" if self.stemmer else "none",
            "lemmatizer": "WordNetLemmatizer" if self.lemmatizer else "unavailable",
            "spell_correction_enabled": self.spell_correction_enabled,
            "vocabulary_size": len(self.vocab),
        }
