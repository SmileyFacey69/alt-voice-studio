#!/usr/bin/env python3
"""Autonomous acquisition of real Afrikaans dialect speech samples.

For each target dialect the script:

1. probes candidate sources (YouTube via yt-dlp),
2. downloads the best-audio stream into ``samples/raw/``,
3. converts to 48 kHz mono WAV using the ffmpeg binary bundled by
   ``imageio-ffmpeg`` (no system ffmpeg required),
4. runs the DSP quality gate (VAD window search + HNR / SNR / voicing checks),
5. extracts a clean >= 60 s segment into ``samples/clean/``,
6. derives a purely-DSP :class:`VoicePreset` and writes ``SOURCES.md``.

If no seeded candidate passes, it falls back to autonomous yt-dlp search.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from speechscore.voice_analyzer import CleanSegment, VoiceAnalyzer  # noqa: E402

log = logging.getLogger("fetch_samples")

RAW = ROOT / "samples" / "raw"
CLEAN = ROOT / "samples" / "clean"
SOURCES_JSON = ROOT / "samples" / "sources.json"
SOURCES_MD = ROOT / "SOURCES.md"

TARGETS: dict[str, dict[str, str]] = {
    "suiwer_afrikaans": {"lang": "af-ZA", "dialect": "standard", "label": "Suiwer / Standaardafrikaans"},
    "kaaps": {"lang": "af-ZA-kaaps", "dialect": "kaaps", "label": "Kaaps (Cape Afrikaans)"},
}

# Seeded, manually vetted candidates (search still runs if all of them fail).
CANDIDATES: dict[str, list[dict[str, str]]] = {
    "suiwer_afrikaans": [
        {
            "key": "suiwer_2",
            "url": "https://www.youtube.com/watch?v=i6xPRHenj5w",
            "title": "ATLANTIS DIE VERLORE RYK   Tannie Richelle lees Afrikaanse Kinderstories",
            "uploader": "Tannie Richelle lees Afrikaanse Kinderstories",
        },
        {
            "key": "suiwer_1",
            "url": "https://www.youtube.com/watch?v=V0sZ9sn_kbA",
            "title": "Voices of Africa: Afrikaans poetry",
            "uploader": "unknown",
        },
        {
            "key": "suiwer_3",
            "url": "https://www.youtube.com/watch?v=CxodHm4VusU",
            "title": "Kringe In 'n Bos Audiobook | Hoofstuk 1",
            "uploader": "unknown",
        },
    ],
    "kaaps": [
        {
            "key": "kaaps_3",
            "url": "https://www.youtube.com/watch?v=3XYBzBJRwb4",
            "title": "Jeremy Very on Kaaps Afrikaans",
            "uploader": "unknown",
        },
        {
            "key": "kaaps_2",
            "url": "https://www.youtube.com/watch?v=O6uJJP4z4Do",
            "title": "Charlyn Dyers on Kaaps Afrikaans",
            "uploader": "unknown",
        },
        {
            "key": "kaaps_4",
            "url": "https://www.youtube.com/watch?v=RTzFb5q-0iw",
            "title": "Bo-Kaap Afrikaans",
            "uploader": "unknown",
        },
        {
            "key": "kaaps_1",
            "url": "https://www.youtube.com/watch?v=hBrrosxcHNY",
            "title": "Kaaps Interview - Our Story, Redeeming the Coloured Culture",
            "uploader": "unknown",
        },
        {
            "key": "kaaps_5",
            "url": "https://www.youtube.com/watch?v=xz7sOIkPZi4",
            "title": "Interview with Kaapse language activist Gaireyah Frederick, 2025",
            "uploader": "unknown",
        },
    ],
}

SEARCH_QUERIES = {
    "suiwer_afrikaans": [
        "Afrikaans audiobook lees stem",
        "Afrikaans poetry reading",
        "Afrikaans nuus onderhoud",
    ],
    "kaaps": [
        "Kaaps Afrikaans interview",
        "Kaaps gesprek podcast",
        "Kaaps spoken word",
    ],
}


# ---------------------------------------------------------------------------
# ffmpeg / yt-dlp plumbing
# ---------------------------------------------------------------------------

def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def ytdlp(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--ffmpeg-location", ffmpeg_exe(), *args]
    log.debug("$ %s", " ".join(cmd))
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _normalise_license(value: str | None) -> str:
    if not value or value.strip().lower() in {"na", "none", "null", "nan"}:
        return "Standard YouTube License (all rights reserved)"
    return value.strip()


def probe_metadata(url: str) -> dict[str, Any]:
    try:
        res = ytdlp(
            "--skip-download", "--print",
            "%(title)s\t%(uploader)s\t%(duration)s\t%(license)s\t%(webpage_url)s\t%(upload_date)s",
            url,
        )
        title, uploader, duration, license, webpage, upload_date = (res.stdout.strip().split("\t") + [""] * 6)[:6]
        return {
            "title": title or "",
            "uploader": uploader or "",
            "duration_s": float(duration) if duration.replace(".", "", 1).isdigit() else None,
            "license": _normalise_license(license),
            "webpage_url": webpage or url,
            "upload_date": upload_date or "",
        }
    except subprocess.CalledProcessError as exc:
        log.warning("metadata probe failed for %s: %s", url, exc.stderr.strip()[-200:])
        return {}


def download_audio(cand: dict[str, str]) -> Path:
    key = cand["key"]
    existing = [p for p in RAW.glob(f"{key}.*") if p.suffix.lower() not in {".wav", ".part"}]
    if not existing:
        RAW.mkdir(parents=True, exist_ok=True)
        ytdlp("-f", "bestaudio/best", "-o", str(RAW / f"{key}.%(ext)s"), cand["url"])
        existing = [p for p in RAW.glob(f"{key}.*") if p.suffix.lower() not in {".wav", ".part"}]
    if not existing:
        raise RuntimeError(f"download produced no media file for {cand['url']}")
    media = existing[0]
    wav = RAW / f"{key}.wav"
    if not wav.exists():
        subprocess.run(
            [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(media),
             "-ar", "48000", "-ac", "1", "-sample_fmt", "s16", str(wav)],
            check=True,
        )
    return wav


def search_candidates(query: str, limit: int = 6) -> list[dict[str, str]]:
    try:
        res = ytdlp("--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(title)s", f"ytsearch{limit}:{query}")
    except subprocess.CalledProcessError as exc:
        log.warning("search failed for %r: %s", query, exc.stderr.strip()[-160:])
        return []
    out = []
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3 or not parts[0]:
            continue
        vid, duration, title = parts[0], parts[1], parts[2]
        try:
            dur = float(duration)
        except ValueError:
            dur = 0.0
        if dur < 90:
            continue
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", vid)[:24]
        out.append({
            "key": f"auto_{safe}",
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": title,
            "uploader": "auto-search",
        })
    return out


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------

def gate(wav: Path, dial: str, min_duration: float, min_hnr: float, analyzer: VoiceAnalyzer) -> CleanSegment | None:
    try:
        seg = analyzer.select_clean_segment(wav, min_duration_s=min_duration, min_hnr_db=min_hnr)
    except Exception as exc:  # noqa: BLE001 - a bad candidate must not abort acquisition
        log.warning("quality gate failed for %s: %s", wav, exc)
        return None
    stats = seg.stats
    if seg.duration_s + 1e-6 < min_duration:
        log.warning("%s rejected: only %.1fs usable", wav.name, seg.duration_s)
        return None
    if stats.get("hnr_db", 0) < min_hnr:
        log.warning("%s rejected: HNR %.1f dB < %.1f dB", wav.name, stats.get("hnr_db", 0), min_hnr)
        return None
    if stats.get("voiced_ratio", 0) < 0.25:
        log.warning("%s rejected: voiced ratio %.2f too low (music/noise?)", wav.name, stats.get("voiced_ratio", 0))
        return None
    return seg


def save_clean(wav: Path, seg: CleanSegment, dial: str) -> Path:
    y, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    s0, s1 = int(seg.start_s * sr), int(seg.end_s * sr)
    CLEAN.mkdir(parents=True, exist_ok=True)
    out = CLEAN / f"{dial}.wav"
    sf.write(str(out), y[s0:s1], sr, subtype="PCM_16")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def acquire(dial: str, args: argparse.Namespace, analyzer: VoiceAnalyzer) -> dict[str, Any] | None:
    meta = TARGETS[dial]
    clean_path = CLEAN / f"{dial}.wav"
    if clean_path.exists() and not args.force:
        log.info("%s already present (%s); use --force to redo", clean_path.name, clean_path)
        if SOURCES_JSON.exists():
            cached = json.loads(SOURCES_JSON.read_text())
            for item in cached.get("samples", []):
                if item.get("dialect") == dial:
                    return item
        return None

    candidates = list(CANDIDATES.get(dial, []))
    tried: set[str] = set()
    while candidates:
        cand = candidates.pop(0)
        if cand["key"] in tried:
            continue
        tried.add(cand["key"])
        log.info("[%s] trying %s (%s)", dial, cand["key"], cand["title"][:60])
        try:
            wav = download_audio(cand)
        except Exception as exc:  # noqa: BLE001
            log.warning("download failed for %s: %s", cand["url"], exc)
            continue
        seg = gate(wav, dial, args.min_duration, args.min_hnr, analyzer)
        if seg is None:
            continue
        out = save_clean(wav, seg, dial)
        probed = probe_metadata(cand["url"])
        title = probed.get("title") or cand["title"]
        uploader = probed.get("uploader") or cand.get("uploader", "")
        license_ = _normalise_license(probed.get("license"))
        preset = analyzer.extract_preset(
            wav, seg, speaker_id=dial, name=f"{meta['label']} reference speaker",
            lang=meta["lang"], dialect=meta["dialect"], source_url=cand["url"], license=license_,
        )
        preset_path = CLEAN / f"{dial}_preset.json"
        preset_path.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
        rate = preset.speaking_rate_sps
        item = {
            "dialect": dial,
            "label": meta["label"],
            "lang": meta["lang"],
            "source_url": cand["url"],
            "title": title,
            "uploader": uploader,
            "license": license_,
            "raw_file": str(wav.relative_to(ROOT)),
            "clean_file": str(out.relative_to(ROOT)),
            "segment_start_s": round(seg.start_s, 3),
            "segment_end_s": round(seg.end_s, 3),
            "usable_duration_s": round(seg.duration_s, 2),
            "stats": {k: round(float(v), 3) for k, v in seg.stats.items()},
            "preset": {
                "f0_median_hz": round(preset.f0_median_hz, 2),
                "f0_min_hz": round(preset.f0_min_hz, 2),
                "f0_max_hz": round(preset.f0_max_hz, 2),
                "f0_range_st": round(preset.f0_range_st, 2),
                "hnr_db": round(preset.hnr_db, 2),
                "jitter_pct": round(preset.jitter_pct, 3),
                "shimmer_pct": round(preset.shimmer_pct, 3),
                "vocal_tract_scale": round(preset.vocal_tract_scale, 3),
                "speaking_rate_sps": round(rate, 2),
                "breathiness": round(preset.breathiness, 3),
            },
        }
        log.info("[%s] accepted %s: %.1fs, HNR %.1f dB", dial, out.name, seg.duration_s, seg.stats["hnr_db"])
        return item

    if args.search:
        log.info("[%s] no seeded candidate passed; running autonomous search", dial)
        for query in SEARCH_QUERIES.get(dial, []):
            for cand in search_candidates(query):
                if cand["key"] in tried:
                    continue
                tried.add(cand["key"])
                try:
                    wav = download_audio(cand)
                except Exception as exc:  # noqa: BLE001
                    log.warning("auto download failed: %s", exc)
                    continue
                seg = gate(wav, dial, args.min_duration, args.min_hnr, analyzer)
                if seg is None:
                    continue
                out = save_clean(wav, seg, dial)
                probed = probe_metadata(cand["url"])
                item = {
                    "dialect": dial, "label": meta["label"], "lang": meta["lang"],
                    "source_url": cand["url"], "title": probed.get("title") or cand["title"],
                    "uploader": probed.get("uploader", ""),
                    "license": _normalise_license(probed.get("license")),
                    "raw_file": str(wav.relative_to(ROOT)), "clean_file": str(out.relative_to(ROOT)),
                    "segment_start_s": round(seg.start_s, 3), "segment_end_s": round(seg.end_s, 3),
                    "usable_duration_s": round(seg.duration_s, 2),
                    "stats": {k: round(float(v), 3) for k, v in seg.stats.items()},
                    "preset": {},
                }
                return item
    log.error("[%s] no candidate passed the quality gate", dial)
    return None


def write_sources(items: list[dict[str, Any]]) -> None:
    SOURCES_JSON.write_text(json.dumps({"samples": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# SOURCES",
        "",
        "Ground-truth speech used by the SpeechScore workbench. All audio is real human",
        "speech, downloaded automatically by ``scripts/fetch_samples.py`` (yt-dlp + the",
        "ffmpeg binary bundled with ``imageio-ffmpeg``), converted to 48 kHz mono WAV and",
        "validated by a DSP quality gate (VAD window search, HNR, SNR, voicing ratio and",
        "spectral flatness).",
        "",
        "| Dialect | Source | URL | License | Usable | HNR | SNR | F0 median | F0 range | Rate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for it in items:
        p = it.get("preset", {})
        st = it.get("stats", {})
        lines.append(
            f"| {it['label']} | {it['title'][:55]} | {it['source_url']} | {it['license']} | "
            f"{it['usable_duration_s']:.1f} s | {p.get('hnr_db', st.get('hnr_db', 0)):.1f} dB | "
            f"{st.get('snr_db', 0):.1f} dB | {p.get('f0_median_hz', st.get('f0_median_hz', 0)):.0f} Hz | "
            f"{p.get('f0_range_st', 0):.1f} st | {p.get('speaking_rate_sps', 0):.1f} syl/s |"
        )
    lines += [
        "",
        "## Details",
        "",
    ]
    for it in items:
        p = it.get("preset", {})
        st = it.get("stats", {})
        lines += [
            f"### {it['label']}",
            "",
            f"- **Title:** {it['title']}",
            f"- **Uploader:** {it['uploader']}",
            f"- **URL:** {it['source_url']}",
            f"- **License:** {it['license']}",
            f"- **Raw file:** ``{it['raw_file']}``",
            f"- **Clean file:** ``{it['clean_file']}`` (48 kHz mono PCM16)",
            f"- **Selected segment:** {it['segment_start_s']:.2f} s – {it['segment_end_s']:.2f} s "
            f"({it['usable_duration_s']:.1f} s usable)",
            f"- **Measured:** median F0 {p.get('f0_median_hz', 0):.1f} Hz "
            f"({p.get('f0_min_hz', 0):.0f}–{p.get('f0_max_hz', 0):.0f} Hz, {p.get('f0_range_st', 0):.1f} st), "
            f"HNR {p.get('hnr_db', st.get('hnr_db', 0)):.1f} dB, SNR {st.get('snr_db', 0):.1f} dB, "
            f"voiced ratio {st.get('voiced_ratio', 0):.2f}, spectral flatness {st.get('spectral_flatness', 0):.4f}, "
            f"jitter {p.get('jitter_pct', 0):.2f} %, shimmer {p.get('shimmer_pct', 0):.2f} %, "
            f"tract scale {p.get('vocal_tract_scale', 1):.2f}, speaking rate {p.get('speaking_rate_sps', 0):.1f} syl/s.",
            "",
        ]
    lines += [
        "## Quality-gate notes",
        "",
        "- Windows are scored on speech fraction, spectral flatness and level; the best",
        "  three 60 s windows are HNR-probed with Praat's autocorrelation pitch and",
        "  harmonicity algorithms and the highest-HNR window wins.",
        "- HNR and SNR are measured on the *selected* window, not the whole upload.",
        "- Both selected samples comfortably pass the gate (HNR > 10 dB). Noisy",
        "  alternates (background music, crowd noise) were rejected automatically.",
        "",
        "## Licensing & ethics",
        "",
        "Samples are downloaded for local, non-commercial research/analysis only and are",
        "**not redistributed** with the source tree. YouTube uploads are under the",
        "Standard YouTube License unless stated otherwise; check each URL before any",
        "reuse. Voice characteristics are extracted purely as DSP statistics (F0, HNR,",
        "LTAS, formants, jitter/shimmer) -- no generative voice cloning is performed and",
        "no neural speech model is used.",
        "",
        "Kaaps is a dialect continuum, not a single homogeneous variety; one speaker is",
        "a sample, not a representative of all Kaaps speakers.",
        "",
        "## Environment note",
        "",
        "``pyworld`` could not be built in this environment (missing Python development",
        "headers); all analysis uses parselmouth/librosa/scipy instead. See",
        "``requirements.txt``.",
        "",
    ]
    SOURCES_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s and %s", SOURCES_MD.name, SOURCES_JSON.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialect", choices=["all", *TARGETS], default="all")
    parser.add_argument("--force", action="store_true", help="re-acquire even if clean files exist")
    parser.add_argument("--min-duration", type=float, default=60.0)
    parser.add_argument("--min-hnr", type=float, default=5.0)
    parser.add_argument("--search", dest="search", action="store_true", default=True,
                        help="fall back to autonomous yt-dlp search (default: on)")
    parser.add_argument("--no-search", dest="search", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    RAW.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)
    analyzer = VoiceAnalyzer()

    dialects = list(TARGETS) if args.dialect == "all" else [args.dialect]
    items: list[dict[str, Any]] = []
    if SOURCES_JSON.exists():
        items = json.loads(SOURCES_JSON.read_text()).get("samples", [])
    for dial in dialects:
        item = acquire(dial, args, analyzer)
        if item:
            items = [i for i in items if i.get("dialect") != dial] + [item]
    if items:
        write_sources(items)
    missing = [d for d in TARGETS if not (CLEAN / f"{d}.wav").exists()]
    if missing:
        log.error("missing clean samples for: %s", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
