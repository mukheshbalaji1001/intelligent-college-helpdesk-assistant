"""Knowledge Base Manager & Configuration.

Handles:
  1. AppConfig             — Loads and saves settings from config.json
  2. KBEntry               — Data structure for a single FAQ record
  3. KnowledgeBaseManager  — JSON/CSV loading, validation, CRUD, import/export,
                             and automatic hot-reloading on file changes
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent

# 1. Configuration (editable in config.json or the Settings tab)

@dataclass
class AppConfig:
    """Stores configurable retrieval thresholds, weights, and file paths."""

    app_name: str = "Intelligent College Helpdesk Assistant"
    knowledge_base_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "knowledge_base.json")
    test_dataset_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "test_queries.json")
    similarity_threshold: float = 0.38
    ambiguity_threshold: float = 0.50
    ambiguity_margin: float = 0.06
    top_k: int = 3
    answer_weight: float = 0.70
    word_weight: float = 0.65
    char_weight: float = 0.35
    spell_correction_enabled: bool = True
    spell_min_word_length: int = 4
    spell_cutoff: float = 0.76

    @classmethod
    def load(cls, path: Optional[Path | str] = None) -> "AppConfig":
        cfg_path = Path(path) if path else BASE_DIR / "config.json"
        if not cfg_path.exists():
            return cls()
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tw = raw.get("tfidf_weights", {})
        sc = raw.get("spell_correction", {})
        kb_p = Path(raw.get("knowledge_base_path", "data/knowledge_base.json"))
        test_p = Path(raw.get("test_dataset_path", "data/test_queries.json"))
        return cls(
            app_name=str(raw.get("app_name", cls.app_name)),
            knowledge_base_path=kb_p if kb_p.is_absolute() else BASE_DIR / kb_p,
            test_dataset_path=test_p if test_p.is_absolute() else BASE_DIR / test_p,
            similarity_threshold=float(raw.get("similarity_threshold", 0.38)),
            ambiguity_threshold=float(raw.get("ambiguity_threshold", 0.50)),
            ambiguity_margin=float(raw.get("ambiguity_margin", 0.06)),
            top_k=int(raw.get("top_k", 3)),
            answer_weight=float(raw.get("answer_weight", 0.70)),
            word_weight=float(tw.get("word", 0.65)),
            char_weight=float(tw.get("char", 0.35)),
            spell_correction_enabled=bool(sc.get("enabled", True)),
            spell_min_word_length=int(sc.get("min_word_length", 4)),
            spell_cutoff=float(sc.get("cutoff", 0.76)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "app_name": self.app_name,
            "knowledge_base_path": self._relative(self.knowledge_base_path),
            "test_dataset_path": self._relative(self.test_dataset_path),
            "similarity_threshold": self.similarity_threshold,
            "ambiguity_threshold": self.ambiguity_threshold,
            "ambiguity_margin": self.ambiguity_margin,
            "top_k": self.top_k,
            "answer_weight": self.answer_weight,
            "tfidf_weights": {"word": self.word_weight, "char": self.char_weight},
            "spell_correction": {
                "enabled": self.spell_correction_enabled,
                "min_word_length": self.spell_min_word_length,
                "cutoff": self.spell_cutoff,
            },
        }

    def save(self, path: Optional[Path | str] = None) -> None:
        """Persist settings back to config.json so changes survive restarts."""
        target = Path(path) if path else BASE_DIR / "config.json"
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _relative(p: Path) -> str:
        try:
            return str(Path(p).resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
        except ValueError:
            return str(p)

# 2. FAQ Record

@dataclass
class KBEntry:
    """One verified question-answer record in the knowledge base."""

    id: str
    category: str
    question: str
    answer: str
    paraphrases: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "question": self.question,
            "answer": self.answer,
            "paraphrases": list(self.paraphrases),
            "tags": list(self.tags),
        }

    def search_documents(self) -> List[str]:
        """Primary searchable texts (canonical question, paraphrases, tags)."""
        docs = [self.question, *self.paraphrases]
        if self.tags:
            docs.append(" ".join(self.tags))
        return docs

# 3. Knowledge Base Manager (zero-code extensibility + hot-reload)

class KnowledgeBaseManager:
    """Loads, validates, updates, imports/exports, and hot-reloads FAQ records."""

    CSV_FIELDS = ["id", "category", "question", "answer", "paraphrases", "tags"]

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.entries: List[KBEntry] = []
        self._last_mtime: Optional[float] = None
        self.load()

    def load(self) -> List[KBEntry]:
        """Read and validate every FAQ entry from JSON or CSV."""
        if not self.path.exists():
            raise FileNotFoundError(f"Knowledge base file not found: {self.path}")

        suffix = self.path.suffix.lower()
        if suffix == ".json":
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("JSON knowledge base must be a list of FAQ objects.")
        elif suffix == ".csv":
            with self.path.open("r", encoding="utf-8-sig", newline="") as fh:
                raw = list(csv.DictReader(fh))
        else:
            raise ValueError(f"Unsupported format '{suffix}'. Use .json or .csv.")

        entries: List[KBEntry] = []
        seen_ids: Set[str] = set()
        for idx, item in enumerate(raw, start=1):
            entry = self._validate_entry(item, idx)
            if entry.id in seen_ids:
                raise ValueError(f"Duplicate knowledge base ID: {entry.id}")
            seen_ids.add(entry.id)
            entries.append(entry)

        self.entries = entries
        self._last_mtime = self.path.stat().st_mtime
        return self.entries

    def reload_if_changed(self) -> bool:
        """Auto-reload from disk whenever the file timestamp changes."""
        if not self.path.exists():
            return False
        mtime = self.path.stat().st_mtime
        if self._last_mtime is None or mtime != self._last_mtime:
            self.load()
            return True
        return False

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".csv":
            self.path.write_text(self.export_csv_text(), encoding="utf-8")
        else:
            self.path.write_text(
                json.dumps([e.to_dict() for e in self.entries], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        self._last_mtime = self.path.stat().st_mtime

    def get_by_id(self, entry_id: str) -> Optional[KBEntry]:
        return next((e for e in self.entries if e.id == entry_id), None)

    def categories(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for e in self.entries:
            counts[e.category] = counts.get(e.category, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "total_entries": len(self.entries),
            "total_paraphrases": sum(len(e.paraphrases) for e in self.entries),
            "category_count": len(self.categories()),
            "categories": self.categories(),
        }

    def add_entry(
        self,
        category: str,
        question: str,
        answer: str,
        paraphrases: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        entry_id: Optional[str] = None,
    ) -> KBEntry:
        category, question, answer = category.strip(), question.strip(), answer.strip()
        if not category or not question or not answer:
            raise ValueError("category, question, and answer are all required.")
        assigned_id = (entry_id or "").strip() or self._next_id(category)
        if any(e.id == assigned_id for e in self.entries):
            raise ValueError(f"Entry ID '{assigned_id}' already exists.")
        entry = KBEntry(
            id=assigned_id,
            category=category,
            question=question,
            answer=answer,
            paraphrases=[p.strip() for p in (paraphrases or []) if p and p.strip()],
            tags=[t.strip().lower() for t in (tags or []) if t and t.strip()],
        )
        self.entries.append(entry)
        self.save()
        return entry

    def update_entry(
        self,
        entry_id: str,
        category: Optional[str] = None,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        paraphrases: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> Optional[KBEntry]:
        entry = self.get_by_id(entry_id)
        if entry is None:
            return None
        for attr, val in (("category", category), ("question", question), ("answer", answer)):
            if val is not None:
                if not val.strip():
                    raise ValueError(f"{attr} cannot be empty.")
                setattr(entry, attr, val.strip())
        if paraphrases is not None:
            entry.paraphrases = [p.strip() for p in paraphrases if p and p.strip()]
        if tags is not None:
            entry.tags = [t.strip().lower() for t in tags if t and t.strip()]
        self.save()
        return entry

    def delete_entry(self, entry_id: str) -> bool:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.id != entry_id]
        if len(self.entries) < before:
            self.save()
            return True
        return False

    def import_csv_text(self, csv_text: str) -> Tuple[List[KBEntry], List[str]]:
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        added: List[KBEntry] = []
        errors: List[str] = []
        existing_qs = {e.question.lower().strip() for e in self.entries}
        for row_num, row in enumerate(reader, start=2):
            cat = (row.get("category") or "").strip()
            q = (row.get("question") or "").strip()
            a = (row.get("answer") or "").strip()
            if not cat or not q or not a:
                errors.append(f"Row {row_num}: missing category, question, or answer.")
                continue
            if q.lower() in existing_qs:
                errors.append(f"Row {row_num}: duplicate question skipped.")
                continue
            paras = [p.strip() for p in (row.get("paraphrases") or "").split("|") if p.strip()]
            tags = [t.strip().lower() for t in (row.get("tags") or "").split(",") if t.strip()]
            entry = self.add_entry(cat, q, a, paras, tags)
            existing_qs.add(q.lower())
            added.append(entry)
        return added, errors

    def export_csv_text(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=self.CSV_FIELDS)
        writer.writeheader()
        for e in self.entries:
            writer.writerow({
                "id": e.id,
                "category": e.category,
                "question": e.question,
                "answer": e.answer,
                "paraphrases": "|".join(e.paraphrases),
                "tags": ",".join(e.tags),
            })
        return buf.getvalue()

    def _next_id(self, category: str) -> str:
        prefix = re.sub(r"[^A-Z]", "", category.upper())[:3] or "FAQ"
        nums = [
            int(m.group(1))
            for e in self.entries
            if e.id.startswith(prefix) and (m := re.search(r"(\d+)$", e.id))
        ]
        return f"{prefix}{(max(nums) + 1 if nums else 1):03d}"

    @staticmethod
    def _validate_entry(item: Dict[str, Any], index: int) -> KBEntry:
        if not isinstance(item, dict):
            raise ValueError(f"Entry #{index} must be a JSON object.")
        cat = str(item.get("category") or "").strip()
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        if not cat or not q or not a:
            raise ValueError(f"Entry #{index} is missing required field(s): category, question, answer.")
        raw_p = item.get("paraphrases") or []
        raw_t = item.get("tags") or []
        if isinstance(raw_p, str):
            raw_p = [x.strip() for x in raw_p.split("|") if x.strip()]
        if isinstance(raw_t, str):
            raw_t = [x.strip() for x in raw_t.split(",") if x.strip()]
        return KBEntry(
            id=str(item.get("id") or f"FAQ{index:03d}").strip(),
            category=cat,
            question=q,
            answer=a,
            paraphrases=[str(p).strip() for p in raw_p if str(p).strip()],
            tags=[str(t).strip().lower() for t in raw_t if str(t).strip()],
        )
