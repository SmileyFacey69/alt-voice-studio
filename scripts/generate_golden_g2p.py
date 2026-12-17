#!/usr/bin/env python3
"""Generate the golden G2P fixtures in ``packs/golden/``.

Each fixture line is ``<word or phrase>\\t<expected IPA>``. The expected IPA is
the concatenation of every phoneme produced by ``pack.g2p()`` for the phrase.

Usage::

    python scripts/generate_golden_g2p.py            # regenerate all fixtures
    python scripts/generate_golden_g2p.py --check    # verify fixtures are current
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speechscore.languages.registry import LanguageRegistry  # noqa: E402

GOLDEN_DIR = ROOT / "packs" / "golden"

# Hand-picked words per language, chosen to exercise the interesting rules.
CASES: dict[str, list[str]] = {
    "af-ZA": [
        "die",
        "afrikaanse",
        "taal",
        "is",
        "ryk",
        "geskiedenis",
        "reën",
        "dikwels",
        "kaap",
        "berge",
        "groen",
        "teen",
        "hemel",
        "ons",
        "lees",
        "boeke",
        "musiek",
        "gesels",
        "laat",
        "aand",
        "streek",
        "sy",
        "eie",
        "klank",
        "ritme",
        "verhale",
        "kom",
        "luister",
        "mooi",
        "mekaar",
        "stem",
        "dra",
        "wereld",
        "see",
        "naby",
        "wind",
        "sterk",
        "mense",
        "groet",
        "oop",
        "hande",
        "goeie",
        "môre",
        "gereed",
        "gesprek",
        "ja",
        "hier",
        "wonderlik",
        "vandag",
        "stemme",
        "drie",
        "konsep",
        "winkel",
        "sentrum",
        "hulle",
        "ek",
        "ons",
        "jy",
        "hý",
        "ný",
        "klein",
        "groot",
        "moeder",
        "vader",
        "kind",
        "water",
        "ywer",
        "geweer",
        "motor",
        "trein",
        "huis",
        "boer",
        "voor",
        "na",
        "om",
        "ook",
        "nog",
        "net",
        "maar",
        "want",
        "toe",
        "as",
        "hy",
        "jy",
        "ons",
        "hulle",
    ],
    "af-ZA-kaaps": [
        "djy",
        "ie",
        "gattie",
        "oop",
        "baie",
        "my",
        "bru",
        "mos",
        "hier",
        "ons",
        "praat",
        "anders",
        "die",
        "kaap",
        "mense",
        "sê",
        "vir",
        "nie",
        "gaan",
        "trots",
        "op",
        "taal",
        "van",
        "berg",
        "af",
        "lag",
        "oor",
        "lewe",
        "hoor",
        "daai",
        "klank",
        "dis",
        "kom",
        "ver",
        "het",
        "woorde",
        "wysie",
        "storie",
        "kinders",
        "leer",
        "oumas",
        "oupas",
        "bly",
        "lewendig",
        "in",
        "strate",
        "goeie",
        "môre",
        "gereed",
        "gesprek",
        "wonderlik",
        "vandag",
        "drie",
        "stemme",
        "konsep",
        "winkel",
        "sentrum",
        "ek",
        "jy",
        "ons",
        "hulle",
    ],
    "en-ZA": [
        "the",
        "weather",
        "is",
        "lovely",
        "hello",
        "world",
        "thank",
        "you",
        "english",
        "south",
        "africa",
        "water",
        "winter",
        "summer",
        "mountain",
        "book",
        "music",
        "story",
        "good",
        "morning",
        "evening",
        "friend",
        "family",
        "house",
        "school",
        "river",
        "cloud",
        "green",
        "light",
        "night",
        "city",
        "centre",
        "market",
        "ready",
        "conversation",
        "different",
        "together",
        "language",
        "music",
        "beautiful",
        "speaking",
        "three",
        "voices",
        "one",
        "two",
        "wonderful",
        "man",
        "woman",
        "people",
        "question",
        "answer",
        "because",
        "remember",
        "think",
        "around",
        "always",
        "never",
    ],
    "xh-ZA": [
        "iqanda",
        "ixesha",
        "incwadi",
        "molo",
        "ndiyaphila",
        "enkosi",
        "ndiyakuthanda",
        "mama",
        "ngc",
        "ngx",
        "ngq",
        "gc",
        "gx",
        "gq",
        "amaqha",
        "izihloko",
        "abantwana",
        "umama",
        "ubaba",
        "ukutya",
        "amanzi",
        "ilanga",
        "isihlahla",
        "ilali",
        "ubuntu",
        "inkosi",
        "ulwimi",
        "iqhashi",
        "ihhashi",
        "isibuko",
        "intaka",
        "izinyathelo",
        "ukutya",
        "ukutya",
        "ibali",
        "ixesha",
        "indlu",
        "indlu",
        "umzi",
        "esitolo",
        "iphepha",
        "itoti",
        "isinyathelo",
        "ubusuku",
        "usasa",
        "iqoqo",
        "ulwazi",
        "ubuthakathaka",
        "unyaka",
        "intaka",
        "ilapha",
        "apha",
        "khona",
        "kodwa",
        "ngoba",
        "futhi",
        "kakhulu",
        "kancinci",
    ],
}


def ipa_for(pack, phrase: str) -> str:
    return " ".join(p.ipa for word in pack.g2p(phrase) for p in word.phonemes)


def render_fixture(code: str, registry: LanguageRegistry) -> str:
    pack = registry.get(code)
    lines = [
        f"# Golden G2P fixture for {code} ({pack.name})",
        "# Format: <word or phrase>\\t<expected IPA, space separated>",
        "# Generated by scripts/generate_golden_g2p.py -- review before committing.",
        "",
    ]
    seen: set[str] = set()
    for phrase in CASES.get(code, []):
        if phrase in seen:
            continue
        seen.add(phrase)
        lines.append(f"{phrase}\t{ipa_for(pack, phrase)}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the on-disk fixtures match the current packs instead of writing",
    )
    args = parser.parse_args(argv)

    registry = LanguageRegistry()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    stale: list[str] = []
    for code in CASES:
        expected = render_fixture(code, registry)
        path = GOLDEN_DIR / f"{code}.txt"
        if args.check:
            actual = path.read_text(encoding="utf-8") if path.exists() else ""
            if actual != expected:
                stale.append(code)
        else:
            path.write_text(expected, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)} ({len(CASES[code])} cases)")

    if args.check:
        if stale:
            print(f"stale fixtures: {', '.join(stale)}", file=sys.stderr)
            return 1
        print("all golden fixtures are up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
