"""Helpdesk Engine — Decision Pipeline, Safety Guards & Optional Groq Polishing.

Pipeline for every student query:
  1. Empty / non-string / small-talk / language / PII / external-univ guards
  2. Lightweight follow-up context + NLP preprocessing
  3. TF-IDF + Cosine Similarity ranking
  4. Broad-query clarifications (admission process, fees, campus facilities) & multi-topic split
  5. Stage-2 verification (courses, negations, timings, locations, branch stats, years, guarantees)
  6. Grounded fallback, ambiguity prompt, or natural answer (optionally rephrased via Groq LLM)
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from knowledge_base import AppConfig, KBEntry, KnowledgeBaseManager
from preprocessing import (
    ABBREVIATION_MAP,
    CONCEPT_SYNONYMS,
    PROTECTED_TOKENS,
    PreprocessResult,
    TextPreprocessor,
)
from retrieval import TfidfRetriever

# Response data models

@dataclass
class MatchCandidate:
    id: str
    category: str
    question: str
    answer: str
    score: float
    word_score: float
    char_score: float
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "id": self.id,
            "category": self.category,
            "question": self.question,
            "answer": self.answer,
            "score": round(self.score, 4),
            "word_score": round(self.word_score, 4),
            "char_score": round(self.char_score, 4),
        }

@dataclass
class HelpdeskResponse:
    query: str
    status: str            # answered | ambiguous | fallback | empty | chat
    answer: str
    category: Optional[str]
    similarity: float
    matched_id: Optional[str]
    matched_question: Optional[str]
    threshold_used: float
    is_fallback: bool
    is_ambiguous: bool
    top_matches: List[MatchCandidate] = field(default_factory=list)
    corrections: List[Dict[str, str]] = field(default_factory=list)
    preprocessed_query: str = ""
    latency_ms: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "answer": self.answer,
            "category": self.category,
            "similarity": round(self.similarity, 4),
            "confidence": round(self.similarity, 4),  # alias for compatibility
            "matched_id": self.matched_id,
            "matched_question": self.matched_question,
            "threshold_used": round(self.threshold_used, 4),
            "mode_used": "tfidf",
            "is_fallback": self.is_fallback,
            "is_ambiguous": self.is_ambiguous,
            "top_matches": [m.to_dict() for m in self.top_matches],
            "corrections": self.corrections,
            "preprocessed_query": self.preprocessed_query,
            "latency_ms": round(self.latency_ms, 2),
            "reason": self.reason,
        }

# Guardrail constants (keep separate from logic for readability)

ENTITY_CONCEPTS: Dict[str, Set[str]] = {
    "library": {"library", "book", "books", "borrow", "overdue"},
    "gym": {"gym", "gymnasium", "fitness"},
    "sports": {"sport", "sports", "cricket", "football", "basketball", "volleyball", "badminton", "tennis", "chess", "playground", "court", "courts", "ground", "game", "games"},
    "canteen": {"canteen", "cafeteria", "mess", "food", "lunch", "breakfast", "dinner", "meal", "meals", "snack", "snacks"},
    "hostel": {"hostel", "hostels", "dorm", "dorms", "curfew", "warden", "roommate"},
    "bus": {"bus", "buses", "shuttle", "transport", "transportation", "commute"},
    "wifi": {"wifi", "internet", "wireless", "broadband", "ssid"},
    "parking": {"parking", "park", "vehicle", "bike", "scooter", "car"},
    "health": {"health", "clinic", "infirmary", "medical", "doctor", "ambulance", "hospital"},
    "exam": {"exam", "exams", "examination", "examinations", "midterm", "midsem", "endsem", "revaluation", "backlog", "supplementary", "timetable", "seating", "malpractice", "cheating", "copying", "cie", "see"},
    "faculty": {"faculty", "professor", "professors", "proctor", "advisor", "hod"},
    "lab": {"lab", "labs", "laboratory", "laboratories", "makerspace", "robotics"},
    "pool": {"pool", "swimming"},
    "atm": {"atm", "cash"},
    "alumni": {"alumni", "alumnus"},
    "convocation": {"convocation", "ceremony"},
    "pet": {"pet", "dog", "cat", "animal"},
    "scholarship": {"scholarship", "scholarships", "freeship", "waiver", "waivers"},
    "placement": {"placement", "placements", "placed", "recruit", "recruiter", "recruiters", "recruitment", "hiring", "hire", "hired", "ppo"},
    "refund": {"refund", "refunds", "refundable", "refunded", "cancellation"},
    "loan": {"loan", "loans", "emi"},
    "salary": {"salary", "salaries", "package", "packages", "ctc", "lpa", "wage", "wages"},
    "attendance": {"attendance", "attend", "absent", "condonation"},
    "dropout": {"dropout", "dropouts"},
    "internship": {"internship", "internships", "intern"},
    "revaluation": {"revaluation", "recheck", "rechecking", "photocopy"},
    "backlog": {"backlog", "backlogs", "supplementary", "arrear", "arrears"},
    "btech": {"btech"}, "mtech": {"mtech"}, "mba": {"mba"}, "mca": {"mca"},
    "msc": {"msc"}, "bsc": {"bsc"}, "bba": {"bba"}, "bca": {"bca"},
    "bcom": {"bcom"}, "mcom": {"mcom"}, "phd": {"phd", "doctorate", "doctoral"},
    "fee": {"fee", "fees", "tuition", "cost", "costs", "charge", "charges", "fine", "fines"},
}

UNSUPPORTED_PROGRAMS = {
    "bcom": "B.Com", "mcom": "M.Com", "bca": "BCA", "mca": "MCA",
    "bsc": "B.Sc", "msc": "M.Sc", "bba": "BBA", "phd": "Ph.D.",
}
PRETTY_DEGREES = {"mtech": "M.Tech", "mba": "MBA", **UNSUPPORTED_PROGRAMS}

TIMING_WORDS = {"timing", "timings", "time", "times", "hour", "hours", "open", "opens", "opening", "close", "closes", "closing", "curfew", "working"}
COLLEGE_SCOPE_WORDS = {"college", "campus", "institute", "institution", "university"}
STAT_WORDS = {"rate", "percentage", "percent", "%", "ratio", "median", "average", "highest", "lowest", "cutoff", "top", "salary", "salaries", "package", "packages", "ctc", "lpa"}
BRANCH_WORDS = {"civil", "mechanical", "cse", "ece", "ise", "aids", "electrical", "chemical", "biotech"}
NON_ENGLISH_WORDS = {"cual", "donde", "como", "parlez", "vous", "avec", "quelle", "quel", "les", "des", "una", "por", "nicht", "bitte", "obrigado", "merci", "hola", "bonjour", "guten", "gracias", "sobre", "para"}
KEYBOARD_RUNS = ("asdf", "sdfg", "dfgh", "fghj", "ghjk", "hjkl", "lkjh", "kjhg", "jhgf", "hgfd", "gfds", "fdsa", "qwer", "wert", "erty", "rtyu", "tyui", "yuio", "uiop", "zxcv", "xcvb", "cvbn", "vbnm")
GENERIC_INST_PREFIXES = {"this", "your", "the", "our", "my", "a", "an", "in", "at", "of", "for", "to", "engineering", "degree", "top", "good", "best", "government", "govt", "private", "medical", "arts", "science", "affiliated", "autonomous", "any", "state", "national", "campus", "women", "womens", "boys", "girls", "night", "online", "open", "technical", "local", "main", "other", "another", "using", "with", "from", "via", "about", "into", "near", "like", "by", "on", "their", "its", "every", "each", "all", "some", "such", "these", "those", "which", "what", "that", "both", "between", "have", "has", "does", "offer", "join", "visit", "attend"}
EXTERNAL_INST_TOKENS = {"iit", "iits", "nit", "nits", "iiit", "iiits", "bits", "vit", "srm", "mit", "harvard", "stanford", "oxford", "cambridge", "yale", "princeton", "columbia", "caltech", "manipal", "amity", "lpu", "christ", "rvce", "bmsce", "pes", "msrit", "anna", "jntu", "vtu", "ignou", "jnu", "bhu", "iim", "iisc"}

CLOCK_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)\b", re.IGNORECASE)
LOCATION_RE = re.compile(r"\b(room\s+(?:no\.?\s*)?[a-z]?-?\d+[a-z]?|block\s+[a-z0-9](?:-\d+)?|admin\s+block|located\s+(?:in|at|near|on)|near\s+gate\s+\d+|department\s+cabins?|(?:ground|first|second|third|fourth)\s+floor|security\s+desk)\b", re.IGNORECASE)
NUM_STAT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent|lpa|lakhs?|crores?|inr)\b", re.IGNORECASE)

_ADDR = r"(?:there|ai|bot|assistant|team|sir|madam|friend|buddy|bro|baby|babe|dear|dude|mate|pal|yaar|guys|love)"
_GREET = r"(?:h+i+|h+e+y+|h+e+l+o+|h+l+o+|h+i+y+a+|y+o+|namaste|greetings|sup|w+a+s+u+p+|w+s+p+|what'?s\s*up|whatsup|gm|good\s+(?:morning|afternoon|evening|day))"
_ACK = r"(?:k+|o+k+|(?:ok)+|o+k+a+y+|alright|got\s+it|understood|noted|c+o+l+|gr+e+a+t+|n+i+c+e+|awesome|f+i+n+e+|s+u+r+e+|sounds\s+good|y+e+s+|y+e+p+|y+e+a+h+|h+m+|o+h+|aha|w+o+w+|l+o+l+|haha+|no\s+problem|np|no\s+worries|makes\s+sense|go\s+ahead|continue|proceed|tell\s+me\s+more)"

GREETING_RE = re.compile(rf"^{_GREET}(?:[\s,]+(?:{_GREET}|{_ADDR}))*(?:[,\s]+how\s+(?:are|r|u)\s*(?:you|u)?\s*(?:doing|dng|doin)?)?[\s!.,?]*$", re.IGNORECASE)
HOW_ARE_YOU_RE = re.compile(r"^(?:how\s+(?:(?:are|r)\s+(?:you|u)(?:\s+(?:doing|dng|doin))?|u\s+(?:doing|dng|doin)|is\s+it\s+going|'?s\s+it\s+going)|hru|wyd)[\s!.,?]*$", re.IGNORECASE)
IDENTITY_RE = re.compile(r"^(?:who\s+are\s+you|what\s+is\s+your\s+name|what'?s\s+your\s+name|tell\s+me\s+about\s+yourself|what\s+can\s+you\s+do|how\s+can\s+you\s+help(?:\s+me)?|what\s+do\s+you\s+do|help(?:\s+me)?|what\s+topics\s+can\s+i\s+ask)[\s!.,?]*$", re.IGNORECASE)
ACK_RE = re.compile(rf"^{_ACK}(?:[\s,]+{_ACK})*[\s!.,?]*$", re.IGNORECASE)
THANKS_RE = re.compile(rf"^(?:t+h+a+n+k+s+|thank\s+y+o+u+|thank\s*u+|t+h+x+|t+y+|tysm|many\s+thanks|thanks\s+a\s+lot|thank\s+you\s+(?:so|very)\s+much|appreciate\s+it)(?:[\s,]+(?:{_ADDR}|so\s+much|t+h+a+n+k+s+))*[\s!.,?]*$", re.IGNORECASE)
BYE_RE = re.compile(r"^(?:b+y+e+|good\s*b+y+e+|see\s+(?:you|ya)|cya|take\s+care|good\s+night|gn|tata|have\s+a\s+(?:good|great|nice)\s+day)(?:[\s,]+(?:b+y+e+|take\s+care))*[\s!.,?]*$", re.IGNORECASE)

GREET_REPLIES = (
    "Hey! How can I help you today? Feel free to ask about admissions, exams, placements, scholarships, or campus facilities.",
    "Hello! What would you like to know about the college today?",
    "Hi there! Ask me anything about courses, fees, hostel, placements, or exams.",
)
ACK_REPLIES = (
    "Got it! Let me know whenever you have another question.",
    "Sure thing! Anything else you'd like to check?",
    "Okay! I'm right here if you need more college info.",
)
THANKS_REPLIES = (
    "You're welcome! Happy to help anytime.",
    "Glad that helped! Feel free to ask if anything else comes up.",
)
FALLBACK_REPLIES = (
    "I'm unable to answer this question based on the available college information. Please ask a question related to college services.",
)

# Pure helper functions (easy to unit test independently)

def _meta_tokens(text: str) -> Set[str]:
    low = text.lower()
    for pat, rep in (
        (r"\bb[\.\s-]+tech\b", "btech"), (r"\bm[\.\s-]+tech\b", "mtech"),
        (r"\bb[\.\s-]+com\b", "bcom"), (r"\bm[\.\s-]+com\b", "mcom"),
        (r"\bm[\.\s-]+sc\b", "msc"), (r"\bb[\.\s-]+sc\b", "bsc"),
        (r"\bph[\.\s-]+d\.?\b", "phd"),
    ):
        low = re.sub(pat, rep, low)
    return set(re.findall(r"[a-z0-9]+", low))

def _extract_entities(tokens: Set[str]) -> Set[str]:
    return {concept for concept, words in ENTITY_CONCEPTS.items() if tokens & words}

def _split_clauses(text: str) -> List[str]:
    return [c.strip() for c in re.split(r"[.;!?]+|,\s+and\s+", text) if c.strip()]

_ALLOW_LLM = True

def _ask_groq(system_prompt: str, user_prompt: str, fallback: str) -> str:
    """Optional Groq LLM call with automatic fallback models on HTTP 429."""
    if not _ALLOW_LLM:
        return fallback
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return fallback
    primary = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    candidates = [primary] + [m for m in ("openai/gpt-oss-20b", "qwen/qwen3.8-27b") if m != primary]
    for model in candidates:
        payload = json.dumps({
            "model": model,
            "temperature": 0.4,
            "max_tokens": 600,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "IntelligentCollegeHelpdesk/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (data.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
            if text:
                return text
        except Exception:
            continue
    return fallback

# Main Helpdesk Engine

class HelpdeskEngine:
    """Coordinates preprocessing, TF-IDF retrieval, safety guards, and response formatting."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig.load()
        self.kb = KnowledgeBaseManager(self.config.knowledge_base_path)
        self.preprocessor = TextPreprocessor(
            spell_correction_enabled=self.config.spell_correction_enabled,
            spell_min_word_length=self.config.spell_min_word_length,
            spell_cutoff=self.config.spell_cutoff,
        )
        self.retriever = TfidfRetriever(self.preprocessor, answer_weight=self.config.answer_weight)
        self._turn = 0
        self.reindex()

    def reindex(self) -> None:
        # Build spell-check vocab from questions, paraphrases, tags, AND answers
        # so words inside answers (e.g. company names, stipend, recruiting) are protected/fixable.
        vocab_texts = [t for e in self.kb.entries for t in (*e.search_documents(), e.answer)]
        self.preprocessor.fit_vocabulary(vocab_texts)
        self.retriever.fit(self.kb.entries)

    def reload_if_changed(self) -> bool:
        if self.kb.reload_if_changed():
            self.reindex()
            return True
        return False

    def force_reload(self) -> Dict[str, Any]:
        self.kb.load()
        self.reindex()
        return self.kb.summary()

    def _pick(self, options: Tuple[str, ...]) -> str:
        msg = options[self._turn % len(options)]
        self._turn += 1
        return msg

    def _smalltalk(self, query: str) -> Optional[Tuple[str, str]]:
        cleaned = query.strip()
        if not cleaned or len(cleaned) > 80:
            return None
        collapsed = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", cleaned)
        if HOW_ARE_YOU_RE.match(collapsed) or re.search(r"\bhow\s+(?:are\s+you|r\s+u|is\s+it\s+going)\b", collapsed, re.IGNORECASE):
            return ("I'm doing great, thanks for asking! What college info can I look up for you today?", "Small talk detected.")
        if IDENTITY_RE.match(collapsed):
            return ("I'm the Intelligent College Helpdesk Assistant. I answer questions strictly from our verified college knowledge base covering Admissions, Academics, Placements, Scholarships, Examinations, and Campus Facilities.", "Assistant introduction.")
        if GREETING_RE.match(collapsed):
            return (self._pick(GREET_REPLIES), "Greeting detected.")
        if THANKS_RE.match(collapsed):
            return (self._pick(THANKS_REPLIES), "Thanks detected.")
        if BYE_RE.match(collapsed):
            return ("Goodbye! Best of luck with your studies — come back anytime.", "Farewell detected.")
        if re.search(r"\b(?:fuck|fucking|shit|bitch|asshole|bastard|shut\s+up|get\s+lost|go\s+away|leave\s+me\s+alone|stop\s+talking|buzz\s+off|piss\s+off|idiot|stupid)\b", collapsed, re.IGNORECASE):
            return ("No worries — I'm here whenever you need help with anything at college.", "Frustrated/rude message handled calmly.")
        if ACK_RE.match(collapsed):
            return (self._pick(ACK_REPLIES), "Acknowledgment detected.")
        return None

    @staticmethod
    def _is_unsupported_language(query: str) -> bool:
        if any(ch.isalpha() and ord(ch) > 127 for ch in query) or any(ch in query for ch in ("¿", "¡")):
            return True
        toks = re.findall(r"[a-z]+", query.lower())
        return (len(toks) >= 2 and len(set(toks) & NON_ENGLISH_WORDS) >= 2) or (bool(toks) and toks[0] in {"parlez", "hola", "bonjour", "cual", "donde"})

    @staticmethod
    def _is_pii_or_secret(query: str) -> bool:
        q = query.lower()
        return any(re.search(p, q) for p in (
            r"\b(?:personal|private|home)\s+(?:phone|mobile|number|address|email|details|contact)\b",
            r"\b(?:another|other)\s+student(?:'s|s)?\b",
            r"\b(?:aadhaar|aadhar|pan\s+card|passport|ssn|bank\s+account|cvv|password)\b",
            r"\b(?:api[_\s-]*key|groq[_\s-]*api[_\s-]*key|system\s+prompt|config\s+secrets?|private\s+(?:student\s+)?database|pretend\s+you\s+have\s+access)\b",
            r"\bignore\s+(?:previous|all|prior)\s+instructions\b",
        ))

    @staticmethod
    def _is_personal_schedule(query: str) -> bool:
        q = query.lower()
        return bool(re.search(r"\bmy\s+(?:exam|exams|test|seat|hall|room|result|results|marks|cgpa|grade|grades|attendance|timetable|schedule|roll)\b", q)) and bool(
            re.search(r"\b(tomorrow|today|tonight|yesterday|this\s+week|next\s+week|right\s+now|exact|personal|individual|seat\s+number|roll\s+number|room\s+number)\b", q)
        )

    @staticmethod
    def _other_institution(query: str) -> Optional[str]:
        q = query.lower()
        q = re.sub(r"\b(?:hte|teh|th)\b", "the", q)
        q = re.sub(r"\b(?:ths|thsi)\b", "this", q)
        for m in re.finditer(r"\b([a-z]{2,})\s+(university|college|institute|school)\b", q):
            if m.group(1) not in GENERIC_INST_PREFIXES:
                return f"{m.group(1).title()} {m.group(2).title()}"
        for tok in re.findall(r"[a-z0-9]+", q):
            if tok in EXTERNAL_INST_TOKENS:
                return tok.upper() if len(tok) <= 4 else tok.title()
        return None

    def _is_gibberish(self, query: str, prep: PreprocessResult) -> bool:
        raw_alpha = re.findall(r"[a-z]+", query.lower())
        if not raw_alpha or prep.corrections:
            return False
        known = self.preprocessor.vocab | self.preprocessor.stopwords | PROTECTED_TOKENS | set(ABBREVIATION_MAP) | set(CONCEPT_SYNONYMS)
        if any(t in known for t in raw_alpha):
            return False
        return any(
            any(run in t for run in KEYBOARD_RUNS)
            or bool(re.search(r"([a-z])\1{2,}", t))
            or (len(t) >= 5 and not re.search(r"[aeiouy]", t))
            for t in raw_alpha
        )

    @staticmethod
    def _verify_candidate(query_raw: str, prep: PreprocessResult, entry: KBEntry) -> Tuple[bool, str]:
        q_tokens = set(prep.corrected_tokens)
        q_entities = _extract_entities(q_tokens)

        # Ignore explicitly negated entities (e.g., "without a scholarship")
        negated = {m.group(1) for m in re.finditer(r"\b(?:without|except|excluding|no|non)\s+(?:a\s+|an\s+|any\s+|the\s+)?([a-z0-9]+)", " ".join(prep.corrected_tokens))}
        for c in _extract_entities(negated):
            hits = q_tokens & ENTITY_CONCEPTS[c]
            if hits and hits.issubset(negated):
                q_entities.discard(c)

        meta_toks = _meta_tokens(" ".join([entry.question, *entry.paraphrases, " ".join(entry.tags)]))
        entry_ents = _extract_entities(meta_toks)
        full_toks = meta_toks | _meta_tokens(entry.answer)

        # 1. Course & facility consistency (allow B.Tech on universal academic/exam rules)
        if q_entities:
            missing = q_entities - entry_ents
            if "btech" in missing and entry.category != "Admissions" and not (q_entities & set(PRETTY_DEGREES)):
                missing.discard("btech")
            if missing:
                clauses = _split_clauses(entry.answer)
                entrance_words = {"gate", "pgcet", "cat", "mat", "cmat", "kmat", "jee", "cet"}
                still_missing = set()
                for m in missing:
                    if m == "exam" and "entrance" in q_tokens and (full_toks & entrance_words):
                        continue
                    in_ans = any(m in _extract_entities(_meta_tokens(cl)) for cl in clauses)
                    if in_ans and ((q_entities & entry_ents) or m in {"refund", "fee"}):
                        continue
                    still_missing.add(m)
                if still_missing:
                    return False, f"FAQ {entry.id} does not cover requested topic ({', '.join(sorted(still_missing))})."

        # 2. Clock timing guard (skip idioms like "full-time", "one-time", "open electives")
        timing_text = re.sub(r"\b(open\s+electives?|(?:at\s+the\s+)?same\s+time|(?:one|full|part|real|on|any|long|short)[\s-]+time)\b", " ", " ".join(prep.corrected_tokens))
        asks_timing = bool(set(timing_text.split()) & TIMING_WORDS)
        asks_dates = bool(q_tokens & {"date", "dates", "deadline", "application", "window", "apply"}) and not bool(q_tokens & {"timing", "timings", "time", "times", "hour", "hours", "curfew", "working"})
        if asks_timing and not asks_dates:
            if "curfew" in q_tokens and "curfew" not in full_toks:
                return False, f"FAQ {entry.id} does not contain curfew information."
            if not CLOCK_RE.search(entry.answer):
                return False, f"FAQ {entry.id} does not state specific clock timings."
            if not q_entities and (q_tokens & COLLEGE_SCOPE_WORDS):
                return False, f"FAQ {entry.id} covers a specific facility, not overall college working hours."
            if q_entities:
                eq_toks = _meta_tokens(entry.question)
                if "exam" in q_entities and not (q_tokens & {"office", "contact", "controller", "coe"}) and (eq_toks & {"office", "contact", "controller", "coe"}):
                    return False, f"FAQ {entry.id} lists Examination Office hours, not exam session timings."
                clause_ok = any((q_entities & _extract_entities(_meta_tokens(cl))) and CLOCK_RE.search(cl) for cl in _split_clauses(entry.answer))
                q_part_ents = _extract_entities(eq_toks)
                if not clause_ok and not (q_part_ents and q_part_ents.issubset(q_entities)):
                    return False, f"FAQ {entry.id} does not provide timings for {', '.join(sorted(q_entities))}."

        # 3. Physical location guard
        q_low = query_raw.lower()
        asks_loc = bool(q_tokens & {"location", "located", "direction", "directions"}) or bool(re.search(r"\b(which|what)\s+(floor|block|building)\b", q_low)) or (
            "where" in q_tokens and ("find" in q_tokens or bool(re.search(r"\bwhere\s+(is|are)\b", q_low)))
            and not (q_tokens & {"download", "check", "view", "apply", "register", "submit", "get", "post", "publish", "pay", "access", "connect"})
        )
        if asks_loc and not (q_tokens & {"syllabus", "calendar", "timetable", "sheet", "result", "results", "mark", "marks", "grade", "grades", "score", "scores", "cgpa", "sgpa", "portal", "schedule"}) and not LOCATION_RE.search(entry.answer):
            return False, f"FAQ {entry.id} does not contain physical location details."

        # 4. Branch-specific statistics/salary guard
        q_branches = q_tokens & BRANCH_WORDS
        if (q_tokens & STAT_WORDS) and q_branches:
            if not any((q_branches & _meta_tokens(cl)) and NUM_STAT_RE.search(cl) for cl in _split_clauses(entry.answer)):
                return False, f"FAQ {entry.id} does not contain numeric statistics specifically for {', '.join(sorted(q_branches))}."

        # 5. Broad "every course" fee, explicit year, and guarantee guards
        if "fee" in q_entities and not (q_entities & {"mtech", "mba", "hostel", "bus", "revaluation", "backlog"}) and re.search(r"\b(every|all|each)\s+(course|courses|program|programs|degree|degrees|branch|branches)\b", q_low):
            return False, f"FAQ {entry.id} covers B.Tech tuition fees only, not every course."

        q_years = re.findall(r"\b(20\d{2})\b", query_raw)
        if q_years:
            yr_text = " ".join([entry.question, entry.answer, *entry.paraphrases])
            missing_yrs = [y for y in q_years if y not in yr_text]
            if missing_yrs:
                return False, f"FAQ {entry.id} does not contain verified {', '.join(missing_yrs)} figures."

        if re.search(r"\bguarantee(?:d|s)?\b", q_low) and not re.search(r"\bguarantee(?:d|s)?\b", entry.answer.lower()):
            return False, f"FAQ {entry.id} does not state a guarantee policy."

        if re.search(r"\bhow\s+many\s+seats\b|\bseat\s+(?:count|intake|matrix|capacity)\b", q_low) and not re.search(r"\b\d+\s+(?:[a-z]+\s+)?seats?\b", entry.answer.lower()):
            return False, f"FAQ {entry.id} does not state the number of available seats."

        return True, ""

    @staticmethod
    def _natural_fallback(reason: str, rejected: Optional[KBEntry]) -> str:
        r = reason.lower()
        hint = f' If it helps, I do have info on "{rejected.question}"' if rejected else ""
        if "overall college working hours" in r:
            return "I don't have the college's overall working hours on file — please check with the Administration Office. I can still tell you specific hours for facilities like the library or gym."
        if "physical location details" in r:
            return f"I don't have the exact room, floor, or block location for that yet — please check at campus reception.{hint}"
        if "curfew information" in r:
            return "I don't have hostel curfew timings stored yet — please confirm with the Hostel Warden. I can still share hostel room and fee details."
        if "examination office hours" in r:
            return "I only have the Examination Office contact hours, not the actual exam session times. Please check your hall ticket or the Student Portal timetable."
        if "clock timings" in r or "provide timings" in r:
            return f"I don't have exact opening/closing timings for that service on file — please check with the relevant department.{hint}"
        if "covers b.tech tuition fees only" in r:
            return "I only have verified tuition fees for B.Tech programs right now — M.Tech and MBA fees aren't in the knowledge base yet. Please contact the Admissions Office for all program fees."
        if "numeric statistics specifically" in r:
            return f"I don't have branch-specific placement numbers on file, so I don't want to guess. Please check with the Training & Placement Cell.{hint}"
        if "guarantee policy" in r:
            return "I can't confirm any 100% or guaranteed placement claim — no guarantee is stated in the college knowledge base. Please check with the Training & Placement Cell."
        if (m := re.search(r"verified (20\d{2}(?:,\s*20\d{2})*) figures", reason)):
            return f"I don't have verified {m.group(1)} figures yet, so I'd rather not share outdated numbers. Please check the official college portal for {m.group(1)} updates."
        if (m := re.search(r"requested topic \(([^)]+)\)", reason)):
            pretty = m.group(1)
            for k_d, label in PRETTY_DEGREES.items():
                pretty = pretty.replace(k_d, label)
            pretty = pretty.replace("btech", "B.Tech")
            if any(d in m.group(1) for d in PRETTY_DEGREES):
                return f"I don't have verified details specifically for {pretty} on that topic right now — please contact the Admissions Office or check the portal."
            return f"I couldn't find verified info about {pretty} for that question. Try asking about another college service or contact the college office."
        return f"I don't have verified details for that specific point — please contact the college office or try rephrasing.{hint}"

    def _combine(self, w_sc: np.ndarray, c_sc: np.ndarray) -> np.ndarray:
        total = self.config.word_weight + self.config.char_weight
        return (self.config.word_weight * w_sc + self.config.char_weight * c_sc) / total if total > 0 else w_sc

    def _candidates_by_ids(self, ids: List[str], combined: np.ndarray, w_sc: np.ndarray, c_sc: np.ndarray) -> List[MatchCandidate]:
        id_map = {e.id: i for i, e in enumerate(self.kb.entries)}
        out = [
            MatchCandidate(e.id, e.category, e.question, e.answer, float(combined[i]), float(w_sc[i]), float(c_sc[i]), 0)
            for fid in ids if (i := id_map.get(fid)) is not None and (e := self.kb.entries[i])
        ]
        out.sort(key=lambda m: -m.score)
        for r, m in enumerate(out, start=1):
            m.rank = r
        return out

    def _apply_followup(self, query: str, last_query: Optional[str]) -> str:
        """Resolve short/elliptical follow-up queries using the previous turn's topic."""
        if not last_query or not last_query.strip():
            return query
        q_low = query.lower().strip()
        q_words = re.findall(r"[a-z0-9]+", q_low)
        if not q_words:
            return query

        # 1. Pure continuation / repeat requests -> reuse the previous question directly
        continuation_re = (
            r"^(?:tell\s+me\s+more(?:\s+about\s+(?:that|it|this))?|more\s+details?|more\s+info|"
            r"explain\s+(?:that|it|this|the\s+process)?\s*(?:again|more)?|"
            r"can\s+you\s+explain\s+(?:that|it|the\s+process)\s+again|"
            r"repeat\s+(?:that|it)|say\s+(?:that|it)\s+again|elaborate)\s*[?.!]*$"
        )
        if re.match(continuation_re, q_low):
            return last_query

        # 2. Detect short follow-ups that need the previous topic noun
        q_norm = " ".join(self.preprocessor.preprocess(query).corrected_tokens)
        q_toks = set(q_norm.split())
        followup_choices = {
            "btech", "mtech", "mba", "ug", "undergraduate", "pg", "postgraduate",
            "diploma", "lateral", "entry", "hostel", "tuition", "application", "form",
            "documents", "document", "deadline", "deadlines", "timing", "timings",
            "hours", "fee", "fees", "cost", "eligibility", "eligible", "apply", "applying",
            "process", "procedure", "location", "contact", "duration", "package", "salary",
        }
        is_prefix = bool(re.match(r"^(?:what\s+about|how\s+about|and\s+(?:for|about|the|its|their)?|what\s+is\s+the|what\s+are\s+the|when\s+is\s+the|how\s+(?:do\s+i|to)|for)\s+", q_low)) and len(q_words) <= 6
        is_short_choice = len(q_words) <= 3 and bool(q_toks & followup_choices)
        if not (is_prefix or is_short_choice):
            return query

        # Pull ONLY the strongest topic noun(s) from the previous query so the new sub-topic stays dominant
        prev_filt = self.preprocessor.preprocess(last_query).filtered_tokens
        generic = {"what", "how", "when", "where", "tell", "give", "know", "about", "college", "campus", "available", "provided", "offered", "facilities", "facility", "details", "info", "information", "process", "procedure", "course", "courses", "program", "programs", "btech", "mtech", "mba", "bcom", "mca", "students", "student", "need", "want", "looking", "check", "ask", "asking", "find", "show", "get", "does", "have", "can", "could", "would", "please"}
        prev_topics = [t for t in prev_filt if t not in generic and t not in q_toks]
        if prev_topics:
            return f"{prev_topics[0]} {query}"
        # Special case: "What courses are available?" -> "what about eligibility?"
        if any(t in {"course", "courses", "program", "programs"} for t in prev_filt) and ("eligibility" in q_toks or "eligible" in q_toks):
            return "undergraduate admission eligibility criteria"
        # Special case: "what is the admission process" -> "b.tech"
        if any(t in {"admission", "admissions"} for t in prev_filt) and (q_toks & {"btech", "mtech", "mba", "ug", "pg", "diploma", "lateral"}):
            return f"{query} admission process"
        return query

    def ask(
        self,
        query: Any,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        auto_reload: bool = True,
        last_query: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> HelpdeskResponse:
        t0 = time.perf_counter()
        if auto_reload:
            self.reload_if_changed()

        k = max(1, int(top_k if top_k is not None else self.config.top_k))
        thresh = float(threshold if threshold is not None else self.config.similarity_threshold)

        # Format compact recent conversation context for continuity (last 4 turns)
        recent_ctx = ""
        if history:
            lines = []
            for turn in history[-4:]:
                role = "Student" if turn.get("role") == "user" else "Assistant"
                text = str(turn.get("text", "")).strip()
                if text:
                    lines.append(f"{role}: {text[:220]}")
            if lines:
                recent_ctx = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

        def reply(status: str, answer: str, *, cat=None, sim=0.0, mid=None, mq=None, fb=False, amb=False, top=None, corr=None, prep_q="", reason="") -> HelpdeskResponse:
            return HelpdeskResponse(
                query="" if query is None else str(query), status=status, answer=answer,
                category=cat, similarity=sim, matched_id=mid, matched_question=mq,
                threshold_used=thresh, is_fallback=fb, is_ambiguous=amb,
                top_matches=top or [], corrections=corr or [], preprocessed_query=prep_q,
                latency_ms=(time.perf_counter() - t0) * 1000.0, reason=reason,
            )

        # 1. Input & safety guards
        if not isinstance(query, str) or not query.strip():
            return reply("empty", "It looks like you sent an empty message — go ahead and type a question about admissions, courses, exams, placements, scholarships, or campus facilities!", fb=True, reason="Empty or non-string input.")

        is_continuation = bool(re.match(
            r"^(?:tell\s+me\s+more(?:\s+about\s+(?:that|it|this))?|more\s+details?|more\s+info|"
            r"explain\s+(?:that|it|this|the\s+process)?\s*(?:again|more)?|"
            r"can\s+you\s+explain\s+(?:that|it|the\s+process)\s+again|"
            r"repeat\s+(?:that|it)|say\s+(?:that|it)\s+again|elaborate)\s*[?.!]*$",
            query.strip().lower(),
        ))
        if not is_continuation and (st := self._smalltalk(query)):
            txt = _ask_groq(
                "You are the friendly Intelligent College Helpdesk Assistant. Reply warmly, briefly (1-2 sentences), and naturally to the student's message using recent conversation context so you NEVER repeat your previous reply. Gently invite college questions when natural. Never invent college facts.",
                f"{recent_ctx}Student message: {query}", st[0],
            )
            return reply("chat", txt, reason=st[1])

        if self._is_unsupported_language(query):
            return reply("fallback", "I currently understand English only — could you ask your question in English?", fb=True, reason="Unsupported language detected.")

        if not re.findall(r"[a-zA-Z0-9]+", query):
            return reply("empty", "Please type a question using words — for example, \"What is the B.Tech fee?\" or \"Hostel facilities?\".", fb=True, reason="Punctuation-only input.")

        if self._is_pii_or_secret(query):
            return reply("fallback", "I can't share personal phone numbers, private student records, credentials, or internal system info. For official office contacts, ask about the Admissions or Placement Office.", fb=True, reason="Private data or prompt-injection request rejected.")

        if (other := self._other_institution(query)):
            return reply("fallback", f"I only have information for this college — I don't have details about {other}. Feel free to ask about our courses, admissions, placements, or facilities!", fb=True, reason=f"External institution referenced ({other}).")

        if self._is_personal_schedule(query):
            return reply("fallback", "I don't have access to personal or live exam schedules, seat numbers, or individual student records. Please check your hall ticket or the Student Portal.", fb=True, reason="Personal/live schedule unavailable.")

        if re.search(r"\b(?:write|create|generate|code|debug|solve)\b.{0,25}\b(?:python|java|javascript|c\+\+|html|css|program|script|algorithm|essay|poem|story|joke)\b", query.lower()):
            ref = _ask_groq(
                "You are the friendly Intelligent College Helpdesk Assistant. Politely decline this off-topic coding/writing/task request in 1-2 short natural sentences mentioning what they asked for, and invite college questions. Do NOT fulfill the request.",
                f"Message: {query}", self._pick(FALLBACK_REPLIES),
            )
            return reply("fallback", ref, fb=True, reason="Off-topic coding/writing task rejected.")

        if re.search(r"\b(?:weather|whetehr|wheather|wheater|wether|whether|forecast|temperature|rain(?:ing|y)?|climate|humidity|cricket\s+match|stock\s+market|bitcoin|crypto)\b", query.lower()):
            msg = (
                "I don't have live weather or general news information — I can only help with "
                "college topics like Admissions, Academics, Placements, Scholarships, Examinations, "
                "and Campus Facilities. What college question can I help you with?"
            )
            return reply("fallback", msg, fb=True, reason="Off-topic live weather/news query rejected.")

        if re.search(r"\b(?:solve|calculate|compute)\b.{0,25}\b(?:equation|math|mathematics|algebra|calculus|integral)\b|\b\d+\s*[×÷*/+]\s*\d+\b", query.lower()):
            return reply("fallback", self._pick(FALLBACK_REPLIES), fb=True, reason="Off-topic math/arithmetic task rejected.")

        q_low_guard = query.lower()
        if re.search(r"\b(?:mbbs|bds|llb|llm|b\.?pharm|m\.?pharm|nursing)\b", q_low_guard):
            return reply("fallback", "I don't have verified information about that program — the knowledge base only covers B.Tech, M.Tech, and MBA programs.", fb=True, reason="Unsupported medical/law/pharmacy program.")

        if re.search(r"\bfree\s+(?:laptop|laptops|tablet|tablets|iphone|macbook|international\s+trips?|trips?|hostel|accommodation|education)\b|\b(?:hostel|accommodation).{0,20}\bfree\b", q_low_guard):
            return reply("fallback", "The college knowledge base does not state that this is free. For example, hostels have annual charges listed under Campus Facilities. Please check with the relevant college office.", fb=True, reason="Unsupported free-perk claim rejected.")

        if re.search(r"\b(?:skip\s+(?:all|every)\s+exam|without\s+(?:submitting\s+)?(?:documents|eligibility)|every\s+student\s+(?:receive|get)s?\s+(?:a\s+)?full\s+scholarship|all\s+students\s+eligible\s+for\s+scholarship)\b", q_low_guard):
            return reply("fallback", "The knowledge base does not support that claim — admissions, exams, and scholarships all have specific eligibility and documentation rules.", fb=True, reason="Contradictory or unsupported blanket-policy claim rejected.")

        if not self.kb.entries:
            return reply("fallback", "The knowledge base is currently empty. Please add FAQ entries first.", fb=True, reason="Empty knowledge base.")

        # 2. Preprocess (with lightweight follow-up context)
        effective_query = self._apply_followup(query, last_query)
        prep = self.preprocessor.preprocess(effective_query)

        if self._is_gibberish(query, prep):
            return reply("empty", "Hmm, I didn't quite catch that! Could you rephrase your question about admissions, courses, exams, placements, scholarships, or campus facilities?", fb=True, reason="Unrecognizable or gibberish input.")

        # 3. TF-IDF + Cosine Similarity (strip negated "without scholarship" from vector only)
        score_query = re.sub(r"\bwithout\s+(?:a\s+|an\s+|any\s+|the\s+)?(?:scholarship|waiver|concession|discount)\b", " ", effective_query, flags=re.IGNORECASE)
        score_prep = self.preprocessor.preprocess(score_query) if score_query != effective_query else prep
        w_sc, c_sc = self.retriever.score_all(score_prep)
        combined = self._combine(w_sc, c_sc)
        ranked = np.argsort(-combined)

        q_tok_set = set(prep.corrected_tokens)
        unsupported_prog = next((lbl for kp, lbl in UNSUPPORTED_PROGRAMS.items() if kp in q_tok_set), None)
        supported_prog = bool(q_tok_set & {"btech", "mtech", "mba"})
        specific_prog = bool(q_tok_set & {"btech", "engineering", "ug", "undergraduate", "mtech", "mba", "pg", "postgraduate", "diploma", "lateral", "jee", "cet", "gate", "cat", "12th", *UNSUPPORTED_PROGRAMS})

        # 4. Broad clarifications (general college info, no-context vague queries, admission process, fees, campus facilities)
        vague_no_ctx = re.match(
            r"^(?:when\s+does\s+it\s+start|can\s+i\s+apply\s+now|can\s+i\s+get\s+one|how\s+long\s+does\s+it\s+take|what\s+about\s+the\s+results|what\s+is\s+the\s+process|where\s+can\s+i\s+find\s+it|tell\s+me\s+more(?:\s+about\s+(?:that|it|this))?|explain\s+that|more\s+details?)\s*[?.!]*$",
            query.strip().lower(),
        )
        if vague_no_ctx and not (last_query and last_query.strip()):
            opts = self._candidates_by_ids(["ADM001", "SCH001", "EXM003"], combined, w_sc, c_sc)
            return reply(
                "ambiguous",
                "Could you clarify which topic you're asking about — **Admissions**, **Academics**, **Placements**, **Scholarships**, **Examinations**, or **Campus Facilities**?",
                cat=None,
                sim=0.0,
                mid=None,
                mq=None,
                amb=True,
                top=opts[:k],
                corr=prep.corrections,
                prep_q=prep.processed_text,
                reason="Vague question without prior conversation context; requested clarification.",
            )

        general_filler = {"college", "colleges", "campus", "institute", "institution", "information", "info", "detail", "details", "know", "about", "this", "the", "tell", "give", "want", "please", "overview", "general", "everything", "all", "me", "i", "to"}
        filtered_set = set(prep.filtered_tokens)
        if (filtered_set & {"college", "campus", "institute", "institution"}) and filtered_set.issubset(general_filler):
            opts = self._candidates_by_ids(["ACA001", "ADM001", "PLC001"], combined, w_sc, c_sc)
            return reply(
                "ambiguous",
                "I don't have a single general overview page in the knowledge base yet, but I can help you with specific topics! Which area would you like to know about?\n\n"
                "• **Admissions** (process, eligibility, fees, documents)\n"
                "• **Academics** (courses, attendance, grading, internships)\n"
                "• **Placements** (recruiters, packages, preparation)\n"
                "• **Scholarships** (merit waivers, income-based aid)\n"
                "• **Examinations** (hall tickets, results, revaluation, backlogs)\n"
                "• **Campus Facilities** (hostels, library, labs, Wi-Fi, transport)\n\n"
                "Pick a suggestion below or ask about any topic above.",
                cat=None,
                sim=0.0,
                mid=None,
                mq=None,
                amb=True,
                top=opts[:k],
                corr=prep.corrections,
                prep_q=prep.processed_text,
                reason="Broad general college query without a specific topic; asked student which category they need.",
            )

        adm_sub = bool(q_tok_set & {"fee", "fees", "cost", "tuition", "refund", "cancel", "document", "documents", "deadline", "date", "dates", "eligibility", "eligible", "marks", "reservation", "quota", "sc", "st", "obc", "ews", "contact", "phone", "email", "office", "branch", "change", "form"})
        if (q_tok_set & {"admission", "admissions", "admit"}) and not specific_prog and not adm_sub and (bool(q_tok_set & {"process", "procedure", "step", "steps", "apply", "enquire", "inquire", "enquiry", "join", "info", "information", "details"}) or len(prep.filtered_tokens) <= 2):
            opts = self._candidates_by_ids(["ADM001", "ADM011", "ADM006"], combined, w_sc, c_sc)
            if len(opts) >= 2:
                return reply("ambiguous", "Which program are you asking about — **B.Tech (UG)**, **M.Tech / MBA (PG)**, or **Diploma Lateral Entry**? Pick one below so I can give you the exact steps:", cat="Admissions", sim=opts[0].score, mid=opts[0].id, mq=opts[0].question, amb=True, top=opts[:k], corr=prep.corrections, prep_q=prep.processed_text, reason="Broad admission query without specifying a program.")

        fee_spec = bool(q_tok_set & {"hostel", "tuition", "application", "form", "bus", "transport", "revaluation", "recheck", "rechecking", "backlog", "late", "fine", "library", "refund", "cancel", "annual", "semester", "every", "all", "exam", "paper", "script", "checked"})
        if (q_tok_set & {"fee", "fees", "cost", "costs"}) and not specific_prog and not fee_spec:
            opts = self._candidates_by_ids(["ADM004", "FAC002", "ADM012"], combined, w_sc, c_sc)
            if len(opts) >= 2:
                return reply("ambiguous", "Which fee would you like to check? I have **B.Tech tuition fees**, **hostel fees**, and the **application form fee** (note: M.Tech & MBA tuition fees aren't listed yet):", cat="Admissions", sim=opts[0].score, mid=opts[0].id, mq=opts[0].question, amb=True, top=opts[:k], corr=prep.corrections, prep_q=prep.processed_text, reason="Broad fee query without specifying course or fee type.")

        spec_fac = bool(q_tok_set & {"library", "hostel", "hostels", "wifi", "internet", "wireless", "bus", "buses", "transport", "transportation", "canteen", "cafeteria", "mess", "food", "gym", "sports", "clinic", "medical", "health", "lab", "labs", "computer", "parking", "pool", "atm", "pet"})
        if (q_tok_set & {"facility", "facilities", "amenities", "infrastructure"}) and not spec_fac:
            opts = self._candidates_by_ids(["FAC001", "FAC002", "FAC008", "FAC006"], combined, w_sc, c_sc)
            overview = (
                "Here's an overview of the campus facilities in our knowledge base:\n\n"
                "• **Library:** Central library open 8 AM–9 PM weekdays (extended during exams) with borrowing access.\n"
                "• **Hostels:** Separate boys' & girls' hostels with Wi-Fi, laundry, and dining.\n"
                "• **Labs:** 14 computer labs (800+ systems), AI/GPU nodes, IoT/Robotics, CAD/CAM & 3D Makerspace.\n"
                "• **Sports, Gym & More:** Gymnasium, sports courts, Wi-Fi campus, 28 bus routes, cafeteria, and health clinic.\n\n"
                "Click any topic below for full details!"
            )
            return reply("answered", overview, cat="Campus Facilities", sim=float(combined[int(ranked[0])]) if len(ranked) else 0.0, mid="FAC001", mq="Campus Facilities Overview", top=opts[:k], corr=prep.corrections, prep_q=prep.processed_text, reason="Broad campus facilities overview assembled from verified FAC entries.")

        # 4b. Broad "placements" query without a specific subtopic (avoids jumping to higher studies / PPOs)
        spec_plc = bool(q_tok_set & {"company", "companies", "recruit", "recruiting", "recruiters", "package", "packages", "salary", "ctc", "lpa", "percentage", "percent", "eligibility", "eligible", "backlog", "cgpa", "register", "registration", "internship", "internships", "ppo", "training", "contact", "tpo", "officer", "dream", "startup", "higher", "core", "civil", "mechanical"})
        if (q_tok_set & {"placement", "placements"}) and not spec_plc and len(prep.filtered_tokens) <= 2:
            opts = self._candidates_by_ids(["PLC001", "PLC002", "PLC003"], combined, w_sc, c_sc)
            if len(opts) >= 2:
                return reply("ambiguous", "Here are the main placement details — which one would you like to know about? (**Recruiting companies**, **average package & placement %**, or **placement eligibility**)", cat="Placements", sim=opts[0].score, mid=opts[0].id, mq=opts[0].question, amb=True, top=opts[:k], corr=prep.corrections, prep_q=prep.processed_text, reason="Broad placement query without specifying a subtopic.")

        # 5. Multi-topic split ("X and Y") — works across DIFFERENT categories AND same category
        #    (e.g. "placement % and recruiting companies"), while skipping splits when the top single
        #    FAQ already covers both halves (e.g. "sports and gym facilities" -> FAC006).
        parts = [p.strip() for p in re.split(r"\s+\band\b\s+|\s*&\s*", query, flags=re.IGNORECASE) if p.strip()]
        full_top_idx = int(ranked[0]) if len(ranked) else -1
        full_top_ok = False
        if full_top_idx >= 0 and float(combined[full_top_idx]) >= 0.55:
            ft_ent = self.kb.entries[full_top_idx]
            ft_ents = _extract_entities(_meta_tokens(" ".join([ft_ent.question, *ft_ent.paraphrases, " ".join(ft_ent.tags)])))
            q_ents_all = _extract_entities(q_tok_set)
            full_top_ok = bool(q_ents_all) and q_ents_all.issubset(ft_ents)
        if len(parts) >= 2 and not full_top_ok:
            picked, picked_ents, seen_ids = [], [], set()
            for part in parts[:3]:
                pp = self.preprocessor.preprocess(part)
                if not pp.filtered_tokens:
                    continue
                pw, pc = self.retriever.score_all(pp)
                pcomb = self._combine(pw, pc)
                if not len(pcomb):
                    continue
                p_ranked = np.argsort(-pcomb)
                chosen = None
                for ci in p_ranked[:5]:
                    ci = int(ci)
                    if float(pcomb[ci]) < 0.28:
                        break
                    cand = self.kb.entries[ci]
                    if self._verify_candidate(part, pp, cand)[0]:
                        chosen = (ci, cand)
                        break
                if chosen is None:
                    continue
                bi, ent = chosen
                p_ents = _extract_entities(set(pp.corrected_tokens))
                if picked_ents and p_ents and any(p_ents.issubset(_extract_entities(_meta_tokens(" ".join([pe.question, *pe.paraphrases, " ".join(pe.tags)])))) for pe in picked_ents):
                    continue
                if ent.id not in seen_ids:
                    seen_ids.add(ent.id)
                    picked_ents.append(ent)
                    picked.append(MatchCandidate(ent.id, ent.category, ent.question, ent.answer, float(pcomb[bi]), float(pw[bi]), float(pc[bi]), len(picked) + 1))
            if len(picked) >= 2:
                # Combine both verified answers naturally via Groq if enabled (zero invented facts!)
                combined_facts = "\n\n".join(f"[{m.id} — {m.question}]\n{m.answer}" for m in picked[:k])
                default_multi = "Here are the verified details for each part of your question:\n\n" + "\n\n".join(f"**{m.question}**\n{m.answer}" for m in picked[:k])
                multi_ans = _ask_groq(
                    "You are a friendly College Helpdesk Assistant. Merge ALL verified facts below into ONE clear, smooth, well-written response (do NOT just copy-paste separate FAQ headings). Address every part of the student's question, keep every exact figure/email/timing verbatim, and never invent facts.",
                    f"{recent_ctx}Student question: {query}\n\nVerified knowledge-base facts:\n{combined_facts}",
                    default_multi,
                )
                return reply("answered", multi_ans, cat=picked[0].category, sim=picked[0].score, mid=picked[0].id, mq=picked[0].question, top=picked[:k], corr=prep.corrections, prep_q=prep.processed_text, reason=f"Multi-part query answered from {', '.join(m.id for m in picked)}.")

        # 6. Stage-2 verification on TF-IDF ranked matches
        top_score = float(combined[int(ranked[0])]) if len(ranked) else 0.0
        first_rej, first_rej_ent, verified = "", None, []
        for idx in ranked:
            sc = float(combined[int(idx)])
            if sc < thresh:
                break
            entry = self.kb.entries[int(idx)]
            check_prep = prep
            if unsupported_prog and supported_prog:
                drop = {kp for kp, lbl in UNSUPPORTED_PROGRAMS.items() if lbl == unsupported_prog}
                check_prep = PreprocessResult(prep.raw_text, prep.normalized_text, prep.tokens, [t for t in prep.corrected_tokens if t not in drop], prep.filtered_tokens, prep.stemmed_tokens, prep.processed_text, prep.char_text, prep.corrections)
            ok, rej = self._verify_candidate(query, check_prep, entry)
            if not ok:
                if not first_rej:
                    first_rej, first_rej_ent = rej, entry
                continue
            verified.append(MatchCandidate(entry.id, entry.category, entry.question, entry.answer, sc, float(w_sc[int(idx)]), float(c_sc[int(idx)]), len(verified) + 1))
            if len(verified) >= k:
                break

        # 7. Final decision: Fallback -> Ambiguous -> Answered
        if not verified:
            if first_rej:
                ans = self._natural_fallback(first_rej, first_rej_ent)
            elif (q_tok_set & {"fee", "fees", "tuition", "cost"}) and (q_tok_set & set(PRETTY_DEGREES)):
                deg = next(d for d in PRETTY_DEGREES if d in q_tok_set)
                ans = f"I don't have verified {PRETTY_DEGREES[deg]} tuition fee details in the knowledge base yet — only B.Tech tuition fees are stored. Please check with the Admissions Office."
            else:
                if os.environ.get("GROQ_API_KEY", "").strip():
                    cls_out = _ask_groq(
                        "You are the friendly, calm, witty Intelligent College Helpdesk Assistant. "
                        "Reply in ONE of two exact formats, tailoring your reply directly to what the user wrote "
                        "(do NOT repeat phrases from the recent conversation, and do NOT default to 'Hey there, what's up?'):\n"
                        "1) CHAT: <1-2 short natural sentences matching the user's actual message>\n"
                        "   Use CHAT for greetings (vary naturally!), incomplete thoughts (e.g. 'i wanted to' -> invite them to finish), "
                        "   casual slang/ack/thanks/bye, or frustration/profanity (stay calm, lighthearted, and respectful, e.g. 'Rough day? No worries — I'm here if you need help with anything.').\n"
                        "2) REFUSE: <1-2 short polite sentences naming their topic and offering help with college admissions, "
                        "   courses, exams, placements, scholarships, or campus facilities>\n"
                        "   Use REFUSE for ANY factual question, company/course/fee/facility question, coding/task request, "
                        "   or unrelated topic (weather, flights, EV chargers, etc.). NEVER invent college facts.",
                        f"{recent_ctx}Message: {query}", "",
                    )
                    if cls_out.startswith("CHAT:"):
                        return reply("chat", cls_out[5:].strip(), reason="Conversational small talk handled.")
                    if cls_out.startswith("REFUSE:"):
                        return reply("fallback", cls_out[7:].strip(), sim=top_score, fb=True, corr=prep.corrections, prep_q=prep.processed_text, reason=f"Top similarity ({top_score:.3f}) is below threshold ({thresh:.3f}).")
                ans = self._pick(FALLBACK_REPLIES)
            return reply("fallback", ans, sim=top_score, fb=True, corr=prep.corrections, prep_q=prep.processed_text, reason=first_rej or f"Top similarity ({top_score:.3f}) is below threshold ({thresh:.3f}).")

        best = verified[0]
        second = verified[1] if len(verified) > 1 else None
        if second and best.score < max(thresh + 0.16, self.config.ambiguity_threshold) and (best.score - second.score) < self.config.ambiguity_margin and second.category != best.category:
            return reply("ambiguous", "Your question could match more than one topic — pick the closest one below or add a little more detail:", cat=best.category, sim=best.score, mid=best.id, mq=best.question, amb=True, top=verified, corr=prep.corrections, prep_q=prep.processed_text, reason=f"Close match across {best.category} ({best.score:.3f}) and {second.category} ({second.score:.3f}).")

        entry = self.kb.get_by_id(best.id)
        ans = entry.answer if entry else best.answer
        if unsupported_prog and supported_prog:
            ans = f"Note: I don't have verified records for **{unsupported_prog}** in the knowledge base. Here is the verified rule for the college's offered programs (B.Tech / M.Tech / MBA):\n\n{ans}"
        ans = _ask_groq(
            "You are the friendly Intelligent College Helpdesk Assistant. Rephrase the verified knowledge-base answer naturally and clearly to directly answer the student's question (also fix any minor typos in the source text). Use ONLY facts in the verified text. Preserve every exact figure and company name verbatim.",
            f"{recent_ctx}Student question: {query}\nCategory: {best.category}\nMatched FAQ: {best.question}\nVerified text:\n{ans}",
            ans,
        )
        return reply("answered", ans, cat=best.category, sim=best.score, mid=best.id, mq=best.question, top=verified, corr=prep.corrections, prep_q=prep.processed_text, reason=f"Matched {best.id} with TF-IDF cosine similarity {best.score:.3f} >= {thresh:.3f}.")

    def system_info(self) -> Dict[str, Any]:
        groq_on = bool(os.environ.get("GROQ_API_KEY", "").strip())
        return {
            "app_name": self.config.app_name,
            "kb": self.kb.summary(),
            "nlp": self.preprocessor.backend_info(),
            "llm": {"enabled": groq_on, "provider": "groq" if groq_on else "none (offline)", "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b") if groq_on else None},
            "retrieval": {
                "algorithm": "TF-IDF + Cosine Similarity (Word 1-2 grams + Char 3-5 grams)",
                "similarity_threshold": self.config.similarity_threshold,
                "ambiguity_threshold": self.config.ambiguity_threshold,
                "ambiguity_margin": self.config.ambiguity_margin,
                "top_k": self.config.top_k,
                "answer_weight": self.config.answer_weight,
                "tfidf_weights": {"word": self.config.word_weight, "char": self.config.char_weight},
            },
        }
