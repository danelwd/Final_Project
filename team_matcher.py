\
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Dict, Tuple
from rapidfuzz import process, fuzz

@dataclass
class TeamNameMatcher:
    canonical_names: Iterable[str]
    scorer: callable = fuzz.WRatio
    score_cutoff: int = 88

    def build_index(self):
        # For process.cdist-like usage we just keep list; rapidfuzz handles it efficiently.
        self._choices = list(dict.fromkeys([c for c in self.canonical_names if isinstance(c, str)]))
        return self

    def match_one(self, name: str) -> Tuple[str, float]:
        if not name:
            return ("", 0.0)
        match, score, _ = process.extractOne(name, self._choices, scorer=self.scorer, score_cutoff=self.score_cutoff) or (None, 0, None)
        return (match or "", float(score))

    def map_series(self, series) -> Dict[str, str]:
        out = {}
        for val in series.dropna().astype(str).unique():
            m, s = self.match_one(val)
            out[val] = m if m else val  # fallback to original if below cutoff
        return out
