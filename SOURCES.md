# SOURCES

Ground-truth speech used by the SpeechScore workbench. All audio is real human
speech, downloaded automatically by `scripts/fetch_samples.py` (yt-dlp + the
ffmpeg binary bundled with `imageio-ffmpeg`), converted to 48 kHz mono WAV and
validated by a DSP quality gate (VAD window search, HNR, SNR, voicing ratio and
spectral flatness).

| Dialect | Source | URL | License | Usable | HNR | SNR | F0 median | F0 range | Rate |
|---|---|---|---|---|---|---|---|---|---|
| Suiwer / Standaardafrikaans | ATLANTIS DIE VERLORE RYK — Tannie Richelle lees Afrikaanse Kinderstories | https://www.youtube.com/watch?v=i6xPRHenj5w | Standard YouTube License (all rights reserved) | 60.0 s | 14.0 dB | 26.5 dB | 204 Hz | 19.5 st | 3.9 syl/s |
| Kaaps (Cape Afrikaans) | Jeremy Very on Kaaps Afrikaans | https://www.youtube.com/watch?v=3XYBzBJRwb4 | Standard YouTube License (all rights reserved) | 60.0 s | 13.5 dB | 33.4 dB | 128 Hz | 11.4 st | 3.7 syl/s |

## Details

### Suiwer / Standaardafrikaans

- **Title:** ATLANTIS DIE VERLORE RYK — Tannie Richelle lees Afrikaanse Kinderstories
- **Uploader:** Afrikaanse Kinderstories
- **URL:** https://www.youtube.com/watch?v=i6xPRHenj5w
- **License:** Standard YouTube License (all rights reserved)
- **Raw file:** `samples/raw/suiwer_2.wav`
- **Clean file:** `samples/clean/suiwer_afrikaans.wav` (48 kHz mono PCM16)
- **Selected segment:** 12.50 s – 72.50 s (60.0 s usable)
- **Measured:** median F0 203.5 Hz (110–338 Hz, 19.5 st), HNR 14.0 dB, SNR 26.5 dB, voiced ratio 0.60, spectral flatness 0.0010, jitter 2.39 %, shimmer 10.37 %, tract scale 1.10, speaking rate 3.9 syl/s.

### Kaaps (Cape Afrikaans)

- **Title:** Jeremy Very on Kaaps Afrikaans
- **Uploader:** Ian Landsberg
- **URL:** https://www.youtube.com/watch?v=3XYBzBJRwb4
- **License:** Standard YouTube License (all rights reserved)
- **Raw file:** `samples/raw/kaaps_3.wav`
- **Clean file:** `samples/clean/kaaps.wav` (48 kHz mono PCM16)
- **Selected segment:** 67.50 s – 127.51 s (60.0 s usable)
- **Measured:** median F0 128.2 Hz (100–192 Hz, 11.4 st), HNR 13.5 dB, SNR 33.4 dB, voiced ratio 0.52, spectral flatness 0.0030, jitter 2.35 %, shimmer 10.73 %, tract scale 1.00, speaking rate 3.7 syl/s.

## Quality-gate notes

- Windows are scored on speech fraction, spectral flatness and level; the best
  three 60 s windows are HNR-probed with Praat's autocorrelation pitch and
  harmonicity algorithms and the highest-HNR window wins.
- HNR and SNR are measured on the *selected* window, not the whole upload.
- Both selected samples comfortably pass the gate (HNR > 10 dB). Noisy
  alternates (background music, crowd noise) were rejected automatically.

## Licensing & ethics

Samples are downloaded for local, non-commercial research/analysis only and are
**not redistributed** with the source tree. YouTube uploads are under the
Standard YouTube License unless stated otherwise; check each URL before any
reuse. Voice characteristics are extracted purely as DSP statistics (F0, HNR,
LTAS, formants, jitter/shimmer) — no generative voice cloning is performed and
no neural speech model is used.

Kaaps is a dialect continuum, not a single homogeneous variety; one speaker is
a sample, not a representative of all Kaaps speakers.

## Environment note

`pyworld` could not be built in this environment (missing Python development
headers); all analysis uses parselmouth/librosa/scipy instead. See
`requirements.txt`.
