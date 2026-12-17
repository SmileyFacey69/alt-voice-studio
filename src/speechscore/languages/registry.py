"""Pluggable language & dialect packs.

A pack is a YAML description of a language's phonology, grapheme-to-phoneme
mapping, and prosody.  A dialect pack inherits from a language pack and
overrides or extends it:

    af_standard.yaml          <- base language
    af_kaaps.yaml   (parent: af-ZA)

The loader performs a deep merge for mappings and keeps an explicit
parent->child chain so that rule lists compose in the right order.
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from ..models import ArticulationMode, Phoneme, Word

log = logging.getLogger(__name__)

_PACK_DIR = Path(__file__).parent
_STRESS_PREFIXES = ("be", "ge", "ver", "ont", "her", "eer")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class LanguagePack:
    """A resolved language or dialect pack."""

    data: dict[str, Any]
    chain: list["LanguagePack"] = field(default_factory=list)  # root -> self

    @property
    def code(self) -> str:
        return self.data.get("code", "und")

    @property
    def name(self) -> str:
        return self.data.get("name", self.code)

    @property
    def parent_code(self) -> str | None:
        return self.data.get("parent")

    @property
    def kind(self) -> str:
        return self.data.get("kind", "language")

    @property
    def prosody(self) -> dict[str, Any]:
        return self.data.get("prosody", {})

    # -- phonology -------------------------------------------------------
    def phoneme_spec(self, ipa: str) -> dict[str, Any]:
        spec = self.data.get("phonemes", {}).get(ipa)
        if spec is None:
            spec = self.data.get("phonemes", {}).get("*")
        spec = dict(spec or {"type": "consonant", "formants": [500, 1500, 2500], "duration_ms": 70})
        override = self.data.get("phoneme_overrides", {}).get(ipa)
        if override:
            spec.update(override)
        return spec

    def class_members(self, name: str) -> set[str]:
        classes = self.data.get("classes", {})
        return set(classes.get(name, []))

    def _matches_class(self, ipa: str, name: str) -> bool:
        if name in {"any", "*"}:
            return True
        return ipa in self.class_members(name)

    # -- G2P -------------------------------------------------------------
    def _grapheme_rules(self) -> list[tuple[str, str]]:
        rules: dict[str, str] = {}
        # root first, child overrides; longer graphemes win
        for pack in self.chain:
            for pair in pack.data.get("graphemes", []) or []:
                g, p = pair[0], pair[1]
                rules[g] = p
            for pair in pack.data.get("graphemes_extra", []) or []:
                rules[pair[0]] = pair[1]
        return sorted(rules.items(), key=lambda kv: -len(kv[0]))

    def _rewrite_rules(self) -> list[dict[str, Any]]:
        rules: list[dict[str, Any]] = []
        for pack in self.chain:
            rules.extend(pack.data.get("allophone_rules", []) or [])
            rules.extend(pack.data.get("rewrite_rules", []) or [])
        return rules

    def _apply_rewrites(self, tokens: list[str]) -> list[str]:
        tokens = list(tokens)
        for rule in self._rewrite_rules():
            match = rule.get("match") or rule.get("from")
            if not match:
                continue
            replace = rule.get("replace", rule.get("to", match))
            out: list[str] = []
            for i, tok in enumerate(tokens):
                if tok != match:
                    out.append(tok)
                    continue
                prev = tokens[i - 1] if i > 0 else None
                nxt = tokens[i + 1] if i + 1 < len(tokens) else None
                if not self._context_ok(rule, prev, nxt, i, len(tokens)):
                    out.append(tok)
                    continue
                if replace:
                    out.extend(str(replace).split())
                # empty replace = deletion
            tokens = out
        return tokens

    def _context_ok(
        self,
        rule: dict[str, Any],
        prev: str | None,
        nxt: str | None,
        index: int,
        length: int,
    ) -> bool:
        if "prev" in rule and prev != rule["prev"]:
            return False
        if "next" in rule and nxt != rule["next"]:
            return False
        if "prev_class" in rule and not (prev is not None and self._matches_class(prev, rule["prev_class"])):
            return False
        if "next_class" in rule and not (nxt is not None and self._matches_class(nxt, rule["next_class"])):
            return False
        if rule.get("word_initial") and index != 0:
            return False
        if rule.get("word_final") and index != length - 1:
            return False
        return True

    def raw_phonemes(self, text: str) -> list[str]:
        """Grapheme-to-phoneme as a flat IPA token list (no prosody)."""
        rules = self._grapheme_rules()
        fallback = self.data.get("fallback_phoneme", "ə")
        tokens: list[str] = []
        for word in re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE):
            i = 0
            while i < len(word):
                for g, p in rules:
                    if word.startswith(g, i):
                        tokens.extend(p.split())
                        i += len(g)
                        break
                else:
                    tokens.append(fallback)
                    i += 1
        return self._apply_rewrites(tokens)

    def g2p(
        self,
        text: str,
        *,
        articulation: ArticulationMode = ArticulationMode.modal,
        duration_scale: float = 1.0,
        stress: bool = True,
    ) -> list[Word]:
        """Convert text to words of phonemes with durations and stress marks."""
        rules = self._grapheme_rules()
        fallback = self.data.get("fallback_phoneme", "ə")
        words: list[Word] = []
        for raw_word in re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE):
            toks: list[str] = []
            i = 0
            while i < len(raw_word):
                for g, p in rules:
                    if raw_word.startswith(g, i):
                        toks.extend(p.split())
                        i += len(g)
                        break
                else:
                    toks.append(fallback)
                    i += 1
            toks = self._apply_rewrites(toks)
            if not toks:
                continue
            vowel_positions = [
                k for k, t in enumerate(toks) if self.phoneme_spec(t).get("type") == "vowel"
            ]
            stress_idx: int | None = None
            if stress and vowel_positions:
                if any(raw_word.startswith(p) for p in _STRESS_PREFIXES) and len(vowel_positions) > 1:
                    stress_idx = vowel_positions[1]
                elif self.data.get("stress_system") == "penultimate":
                    stress_idx = vowel_positions[-2] if len(vowel_positions) > 1 else vowel_positions[-1]
                else:
                    stress_idx = vowel_positions[0]
            phonemes: list[Phoneme] = []
            for k, tok in enumerate(toks):
                spec = self.phoneme_spec(tok)
                dur = float(spec.get("duration_ms", 90)) * duration_scale
                if stress_idx == k:
                    dur *= float(self.prosody.get("stress_duration_factor", 1.25))
                phonemes.append(
                    Phoneme(
                        ipa=tok,
                        duration_ms=max(dur, 15.0),
                        articulation=articulation if spec.get("type") != "click" else ArticulationMode.click,
                        overlap_in_ms=float(spec.get("overlap_in_ms", 22)),
                        overlap_out_ms=float(spec.get("overlap_out_ms", 22)),
                        formants_hz=spec.get("formants"),
                        bandwidths_hz=spec.get("bandwidths"),
                        amplitude=float(spec.get("amplitude", 1.0)),
                        stress=1.0 if stress_idx == k else 0.0,
                        tone=spec.get("tone") or ("H" if self.data.get("tonal") and stress_idx == k else ("L" if self.data.get("tonal") else None)),
                        lang=self.code,
                        dialect=self.data.get("dialect"),
                        tags={"type": spec.get("type", "consonant")},
                    )
                )
            words.append(
                Word(
                    text=raw_word,
                    lang=self.code,
                    dialect=self.data.get("dialect"),
                    phonemes=phonemes,
                )
            )
        return words

    # -- dialect helpers -------------------------------------------------
    def vowel_shift_map(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for pack in self.chain:
            for pair in pack.data.get("vowel_shift", []) or []:
                merged[pair[0]] = pair[1]
        return merged

    def warp_vowel(self, ipa: str) -> str:
        return self.vowel_shift_map().get(ipa, ipa)

    def describe(self) -> str:
        parent = f" -> {self.parent_code}" if self.parent_code else ""
        return f"{self.code} ({self.name}){parent}"


class LanguageRegistry:
    """Loads all ``*.yaml`` packs from a directory and resolves inheritance."""

    def __init__(self, pack_dir: str | Path | None = None) -> None:
        self.pack_dir = Path(pack_dir) if pack_dir else _PACK_DIR
        self._raw: dict[str, dict[str, Any]] = {}
        self._resolved: dict[str, LanguagePack] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted(self.pack_dir.glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            code = data.get("code")
            if not code:
                log.warning("language pack %s has no 'code', skipped", path)
                continue
            self._raw[code] = data
        for code in self._raw:
            self._resolve(code)

    def _resolve(self, code: str, seen: tuple[str, ...] = ()) -> LanguagePack:
        if code in self._resolved:
            return self._resolved[code]
        if code in seen:
            raise ValueError(f"cyclic language inheritance: {seen + (code,)}")
        data = self._raw[code]
        parent_code = data.get("parent")
        if parent_code:
            if parent_code not in self._raw:
                raise KeyError(f"language pack {code!r} inherits missing pack {parent_code!r}")
            parent = self._resolve(parent_code, seen + (code,))
            merged = _deep_merge(parent.data, data)
            pack = LanguagePack(data=merged, chain=parent.chain + [LanguagePack(data=data)])
        else:
            pack = LanguagePack(data=data, chain=[LanguagePack(data=data)])
        self._resolved[code] = pack
        return pack

    def get(self, code: str) -> LanguagePack:
        if code not in self._resolved:
            # allow lookup by short code (af -> af-ZA, af-kaaps -> af-ZA)
            for candidate in self._resolved:
                if candidate.lower().startswith(code.lower()) or code.lower().startswith(candidate.lower()):
                    return self._resolved[candidate]
            raise KeyError(f"unknown language pack {code!r}; available: {sorted(self._resolved)}")
        return self._resolved[code]

    def __getitem__(self, code: str) -> LanguagePack:
        return self.get(code)

    def codes(self) -> list[str]:
        return sorted(self._resolved)

    def all(self) -> list[LanguagePack]:
        return [self._resolved[c] for c in self.codes()]


_default_registry: LanguageRegistry | None = None


def default_registry() -> LanguageRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = LanguageRegistry()
    return _default_registry


def get_language(code: str) -> LanguagePack:
    return default_registry().get(code)
