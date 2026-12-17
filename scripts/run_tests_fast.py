#!/usr/bin/env python3
"""Fast-build test runner: split the suite into parallel shards.

The full suite is dominated by a handful of slow modules (synthesis and
analysis DSP). Splitting the test files into N shards lets CI run them
concurrently on separate runners, and locally it lets you work on one shard
while the others run.

Usage::

    python scripts/run_tests_fast.py                     # run everything (parallel, local)
    python scripts/run_tests_fast.py --shard 0 --num-shards 3
    python scripts/run_tests_fast.py --list
    python scripts/run_tests_fast.py --slowest 10

The shard assignment is deterministic (files are sorted, then distributed
round-robin by an estimated cost), so the same shard index always covers the
same tests. That keeps CI job names and failure reproduction stable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"

# Relative cost estimate per test module, used to balance shards.
# These are wall-clock seconds observed on the reference machine.
COST_HINTS: dict[str, float] = {
    "test_models.py": 2.0,
    "test_languages.py": 2.0,
    "test_dsp_synth.py": 8.0,
    "test_humaniser.py": 6.0,
    "test_voice_analyzer.py": 12.0,
    "test_metrics.py": 5.0,
    "test_click_tone.py": 6.0,
    "test_boundary_metrics.py": 10.0,
    "test_pack_lint.py": 8.0,
    "test_perceptual_eval.py": 6.0,
    "test_streaming.py": 8.0,
}
DEFAULT_COST = 3.0


def test_files() -> list[Path]:
    return sorted(p for p in TESTS.glob("test_*.py"))


def cost_of(path: Path) -> float:
    return COST_HINTS.get(path.name, DEFAULT_COST)


def assign_shards(files: list[Path], num_shards: int) -> list[list[Path]]:
    """Distribute files into ``num_shards`` balanced by estimated cost.

    Uses longest-processing-time-first: the heaviest file goes to the
    currently lightest shard.
    """
    shards: list[list[Path]] = [[] for _ in range(num_shards)]
    loads = [0.0] * num_shards
    for path in sorted(files, key=lambda p: (-cost_of(p), p.name)):
        target = loads.index(min(loads))
        shards[target].append(path)
        loads[target] += cost_of(path)
    for shard in shards:
        shard.sort(key=lambda p: p.name)
    return shards


def run_shard(shard: list[Path], verbose: bool) -> tuple[int, float]:
    cmd = [sys.executable, "-m", "pytest", "-q", *[str(p) for p in shard]]
    if verbose:
        cmd.append("-v")
    start = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT))
    return result.returncode, time.time() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, help="zero-based shard index to run")
    parser.add_argument("--num-shards", type=int, default=3, help="total number of shards")
    parser.add_argument("--list", action="store_true", help="list the shard plan and exit")
    parser.add_argument("--verbose", action="store_true", help="pass -v to pytest")
    parser.add_argument(
        "--slowest",
        type=int,
        default=0,
        help="print the N slowest test durations collected during the run",
    )
    args = parser.parse_args(argv)

    files = test_files()
    if not files:
        print("no test files found", file=sys.stderr)
        return 1

    shards = assign_shards(files, args.num_shards)

    if args.list:
        print(json.dumps({str(i): [p.name for p in s] for i, s in enumerate(shards)}, indent=2))
        return 0

    if args.shard is not None:
        if not 0 <= args.shard < args.num_shards:
            print(
                f"shard {args.shard} out of range for {args.num_shards} shards", file=sys.stderr
            )
            return 2
        selected = [shards[args.shard]]
    else:
        selected = shards

    failures = 0
    timings: list[tuple[float, str]] = []
    for shard in selected:
        names = ", ".join(p.name for p in shard)
        print(f"--- shard: {names} ---", flush=True)
        code, elapsed = run_shard(shard, args.verbose)
        timings.append((elapsed, names))
        if code != 0:
            failures += 1

    for elapsed, names in timings:
        print(f"[{elapsed:7.1f}s] {names}")

    if args.slowest:
        try:
            slowest = sorted(
                json.loads(Path("test_durations.json").read_text(encoding="utf-8")).items(),
                key=lambda kv: -float(kv[1]),
            )[: args.slowest]
            print("\n--- slowest tests ---")
            for name, dur in slowest:
                print(f"  {float(dur):7.2f}s  {name}")
        except (OSError, ValueError, json.JSONDecodeError):
            print("(no duration data available; run with --durations to collect it)")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
