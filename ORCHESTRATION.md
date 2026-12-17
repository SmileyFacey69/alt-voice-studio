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

| Track | Owner model | Files owned | Goal |
|---|---|---|---|
| **T1 — Click & tone realism** | `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b` | `src/speechscore/dsp_synth.py` (click/tonal sections only), `tests/test_click_tone.py` | Real isiXhosa click synthesis (proper closure + burst + aspiration), tone-level realisation, per-pack tone contours |
| **T2 — Boundary & prosody metrics** | `nvidia/qwen/qwen4-35b-a3b` | `src/speechscore/metrics.py`, `tests/test_boundary_metrics.py` | Code-switch boundary glitch index, formant-continuity metric, per-dialect vowel-space analysis |
| **T3 — Pack lint + golden G2P** | `nvidia_3/nemotron-3.5-bolt` | `scripts/lint_packs.py`, `tests/test_pack_lint.py`, `packs/golden/*.txt` | `speechscore pack lint` CLI, schema validation, golden G2P fixtures |
| **T4 — Realtime streaming path** | `nvidia_2/nemotron-3.5-lightning` | `src/speechscore/streaming.py`, `tests/test_streaming.py` | Block-based streaming renderer with ≤20 ms latency budget, allocation-free inner loop |
| **T5 — Perceptual eval harness** | `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b` | `scripts/perceptual_eval.py`, `tests/test_perceptual_eval.py` | ABX/MOS stimulus generation, bootstrap CIs, reproducible panel manifests |
| **T6 — CI & fast-build** | (code lead) | `.github/workflows/*`, `scripts/run_tests_fast.sh`, `pytest.ini` | Parallel test shards, cached `uv` installs, smaller render fixtures |

---

## 3. Fast-build acceleration

* **Parallel test shards.** Split `pytest` by directory/file into N shards and
  run them concurrently (`pytest-xdist` locally, a matrix in CI).
* **Cached installs.** Use `astral-sh/setup-uv` with `cache: true` and a
  committed `uv.lock` so CI never re-resolves the dependency tree.
* **Small render fixtures.** Keep CI on a ≤5 s synthetic score; only nightly
  jobs render the full 60 s experiments.
* **Incremental experiments.** `run_experiments.py --only NN` re-renders one
  experiment instead of all four. Experiment 03 alone is ~2 min of wall clock.
* **Plot caching.** Skip plot regeneration when the source WAV mtime is
  unchanged.

---

## 4. Repository state

* Remote: `https://github.com/SmileyFacey69/alt-voice-studio` (public, MIT).
* `main` tracks `origin/main`; local and remote histories are reconciled.
* Binary artefacts (plot PNGs) are pushed via `git push` (the MCP
  `push_files` route is text-only).
* The credential helper at `~/.git-credentials` supplies the auth token for
  `git push`; `gh` CLI is not installed.
