# ORCHESTRATION — Model Fleet & Workstream Plan

Status: live model matrix + parallel engineering tracks.

## 1. Live model liveness matrix (measured)

Checked on 2026-12-17 with one-token `PONG` probes through `subagent`.

| Model ID | Provider | Free/paid | Result |
|---|---|---|---|
| `opencode/deepseek-v4.1-flash-free` | opencode | free | ❌ `Free usage limit reached` |
| `opencode/muse-ember-1.1-free` | opencode | free | ❌ `Free usage limit reached` |
| `opencode/nemotron-3.5-lightning-free` | opencode | free | ❌ `Free usage limit reached` |
| `opencode/tidepool-alpha-free` | opencode | free | ❌ `Upstream request failed: Model is unavailable` |
| `nvidia/qwen/qwen4-35b-a3b` | nvidia (key) | key | ✅ `PONG nvidia-qwen4` |
| `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b` | nvidia (key) | key | ✅ `PONG nvidia-nemotron-lightning` |
| `nvidia_2/nemotron-3.5-lightning` | nvidia_2 (key) | key | ✅ `PONG nvidia2-lightning` |
| `nvidia_3/nemotron-3.5-bolt` | nvidia_3 (key) | key | ✅ `PONG nvidia3-bolt` |

**Conclusion.** The OpenCode-hosted free tier is exhausted (or the specific free
model IDs are retired). The NVIDIA-key providers (`nvidia`, `nvidia_2`,
`nvidia_3`) are the working fleet. The `opencode/*-free` IDs are kept in the
matrix but are **not dispatchable** until the free quota resets or a provider
is connected.

Additional catalogue entries with `$0` listed cost (not yet probed — all sit
behind an NVIDIA key or the `opencode` free tier, so they follow the same
availability rules as their provider):

* `nvidia/*` — `qwen4-35b-a3b`, `inkling-2-mini`, `inkling-2-small`,
  `nemotron-3.5-bolt-e4b`, `kimi-k3.1-pro`, `minimax-m3.1-flash`,
  `nemotron-3.5-super-vl-120b-a12b`, `step-5-preview`, `glm-5.3-flash`,
  `nemotron-3.5-lightning-30b-a3b`, `nemotron-3-ultra-550b-a55b`.
* `nvidia_2/*` — `nemotron-3-ultra`, `nemotron-3.5-lightning`,
  `minimax-m3.1-flash`.
* `nvidia_3/*` — `nemotron-3-ultra`, `nemotron-3.5-lightning`,
  `nemotron-3.5-bolt`.

### Dispatch rule

Prefer, in order:

1. `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b` — fast, cheap, good at
   mechanical code edits.
2. `nvidia/qwen/qwen4-35b-a3b` — strong general reasoning, good for design.
3. `nvidia_3/nemotron-3.5-bolt` — good for focused implementation.
4. `nvidia_2/nemotron-3.5-lightning` — fast fallback.
5. `nvidia/minimaxai/minimax-m3.1-flash` — cheap filler for mechanical edits.

Do **not** dispatch to `opencode/*-free` until a probe succeeds.

---

## 2. Parallel engineering tracks

Each track owns disjoint files so they can run concurrently without conflict.

| Track | Owner model | Files owned | Status | Result |
|---|---|---|---|---|
| **T1 — Click & tone realism** | `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b` | `dsp_synth.py` (click/tonal sections), `tests/test_click_tone.py` | ✅ done | Closure + place-specific burst (dental 5.5 k / lateral 2.5 k / alveolar 3 k / palatal 2.2 k) + aspiration for voiced/nasal clicks; H/L tone realises as a pitch level relative to the local declination baseline |
| **T2 — Boundary & prosody metrics** | `nvidia/qwen/qwen4-35b-a3b` | `metrics.py`, `tests/test_boundary_metrics.py` | ✅ done | `boundary_glitch_index`, `formant_continuity`, `f0_continuity`, `vowel_space`, `dialect_vowel_distance`, `code_switch_report` (+640 lines, no existing semantics changed) |
| **T3 — Pack lint + golden G2P** | `nvidia_3/nemotron-3.5-bolt` | `scripts/lint_packs.py`, `tests/test_pack_lint.py`, `packs/golden/*` | ✅ done (reworked by code lead) | Linter found **3 real pack bugs** (see below); golden fixtures now cover 86/61/57/58 cases |
| **T4 — Realtime streaming path** | `nvidia_2/nemotron-3.5-lightning` | `src/speechscore/streaming.py`, `tests/test_streaming.py` | ✅ done | 256-sample blocks, preallocated buffers, per-speaker RMS envelope followers, ducking with hysteresis, soft limiter, `latency_report()` |
| **T5 — Perceptual eval harness** | `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b` | `scripts/perceptual_eval.py`, `tests/test_perceptual_eval.py`, `docs/PERCEPTUAL_EVAL.md` | ✅ done | ABX/MOS stimuli, Clopper-Pearson + bootstrap CIs, objective companion report, CLI |
| **T6 — CI & fast-build** | (code lead) | `.github/workflows/ci.yml`, `scripts/run_tests_fast.py` | ✅ done | Cached `uv` installs, py3.10–3.12 matrix, 3-way balanced parallel shards, pack-lint + golden gates, nightly full render |

### Bugs the pack linter surfaced (all fixed)

1. **`en-ZA`**: the `e → ɛ` grapheme produced an IPA symbol that was absent from
   the inventory, so `phoneme_spec('ɛ')` fell back to the generic *consonant*
   template. English "hello" was rendering `/ɛ/` with consonant acoustics.
2. **`en-ZA`**: `-ar/-er/-ir/-or/-ur` were mapped to a single r-coloured vowel,
   so the `r` was consumed and then deleted by the silent-final-`e` rule
   ("water" → `w æ t`, "remember" → `r ɛ m ɛ m b`). The rules now emit the
   vowel and the `r` separately.
3. **`en-ZA`**: no magic-`e` deletion, no `eau` rule, and `ea` was always
   `/iː/` ("weather" → `w iː ð ə r`). Added magic-`e` deletion, `eau → /juː/`,
   `ear`, and context-sensitive `ea → /ɛ/`.
4. **`en-ZA`**: `y` mapped to `/ɪ/` ("family" → `f æ m ɪ l ɪ`). Now `/i/`.
5. **`xh-ZA`**: a rule referenced the class `velar`, which the pack never
   defined.
6. **`af-ZA`**: a final-devoicing rule matched `/ɡ/`, which no grapheme in the
   pack can produce (Afrikaans `g` is always `/x/`) — dead code, removed.

---

## 3. Fast-build acceleration

* **Parallel test shards.** `scripts/run_tests_fast.py` splits the suite into
  balanced shards by estimated cost (longest-processing-time-first). CI runs
  three shards concurrently on separate runners.
* **Cached installs.** CI uses `astral-sh/setup-uv` with `enable-cache: true`
  and `cache-dependency-glob: requirements.txt`, so the dependency tree is
  never re-resolved.
* **Small render fixtures.** CI only runs the full test suite; the 60 s
  experiments run in a separate nightly job.
* **Incremental experiments.** `run_experiments.py --only NN` re-renders one
  experiment. Experiment 03 alone renders in ~61 s.
* **Golden-fixture gate.** CI fails if a pack change makes a golden G2P
  fixture stale, so pack edits cannot silently change pronunciation.

### Measured shard plan (`--list`)

| Shard | Files | Est. cost |
|---|---|---|
| 0 | `test_click_tone.py`, `test_perceptual_eval.py`, `test_voice_analyzer.py` | 24 s |
| 1 | `test_boundary_metrics.py`, `test_metrics.py`, `test_models.py`, `test_streaming.py` | 25 s |
| 2 | `test_dsp_synth.py`, `test_humaniser.py`, `test_languages.py`, `test_pack_lint.py` | 24 s |

---

## 4. Repository state

* Remote: `https://github.com/SmileyFacey69/alt-voice-studio` (public, MIT).
* `main` tracks `origin/main`; local and remote histories are reconciled.
* Binary artefacts (plot PNGs) are pushed via `git push` (the MCP
  `push_files` route is text-only).
* The credential helper at `~/.git-credentials` supplies the auth token for
  `git push`; `gh` CLI is not installed.
* Test suite: **147 passing** (was 49).
