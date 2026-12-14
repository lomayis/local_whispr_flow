"""Evaluate Ollama models against dictation cleanup samples.

Usage:
    python scripts/eval.py --models llama3.2:1b qwen2.5:1.5b-instruct
    python scripts/eval.py --models gemma4:e4b-it-q4_K_M --check-thinking
    python scripts/eval.py --models llama3.2:1b --csv-out results.csv

Pin exact tags (e.g. "gemma4:e4b-it-q4_K_M") so re-runs in N weeks compare
the same artifact rather than whatever upstream is now publishing under
":e4b".

The harness reuses the production prompt from src/whispr_flow/llm/processor.py
so eval results reflect actual app behavior, not a stand-in.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import ollama

# Reuse production prompts so we eval what ships.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from whispr_flow.llm.processor import (
    _CASUAL_TONE,
    _FORMAL_TONE,
    _NEUTRAL_TONE,
    _SYSTEM_PROMPT_TEMPLATE,
    PROMPT_VERSION,
    _strip_think_blocks,
)

_TONE_BY_CONTEXT = {
    "formal": _FORMAL_TONE,
    "casual": _CASUAL_TONE,
    "neutral": _NEUTRAL_TONE,
}


@dataclass
class Sample:
    raw: str
    expected: str
    context_window: str = ""
    app_context: str = "neutral"  # formal | casual | neutral
    category: str = "uncategorized"
    notes: str = ""


@dataclass
class Result:
    model: str
    sample_idx: int
    raw_output: str
    cleaned_output: str
    has_think_leak: bool
    exact_match: bool
    word_f1: float
    norm_edit_distance: float
    ttft_ms: float
    total_ms: float
    eval_tokens: int = 0
    metrics: dict = field(default_factory=dict)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def normalized_edit_distance(predicted: str, expected: str) -> float:
    """Char-level Levenshtein normalized by the longer string. 0 = identical."""
    if not predicted and not expected:
        return 0.0
    return _levenshtein(predicted, expected) / max(len(predicted), len(expected))


def word_f1(predicted: str, expected: str) -> float:
    """Bag-of-words F1. Catches dropped/hallucinated words; insensitive to order."""
    p = predicted.lower().split()
    e = expected.lower().split()
    if not p and not e:
        return 1.0
    if not p or not e:
        return 0.0
    pset, eset = set(p), set(e)
    common = pset & eset
    if not common:
        return 0.0
    precision = len(common) / len(pset)
    recall = len(common) / len(eset)
    return 2 * precision * recall / (precision + recall)


def load_samples(path: Path) -> list[Sample]:
    samples = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        d = json.loads(line)
        samples.append(Sample(**d))
    return samples


def build_prompt(app_context: str) -> str:
    tone = _TONE_BY_CONTEXT.get(app_context, _NEUTRAL_TONE)
    return _SYSTEM_PROMPT_TEMPLATE.format(tone_instruction=tone)


def run_sample(client: ollama.Client, model: str, sample: Sample) -> Result:
    system_prompt = build_prompt(sample.app_context)
    word_count = len(sample.raw.split())

    wall_start = time.perf_counter()
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sample.raw},
        ],
        keep_alive="24h",
        options={
            "temperature": 0,
            "top_p": 1.0,
            "num_predict": max(50, word_count * 2),
        },
        think=False,
    )
    total_ms = (time.perf_counter() - wall_start) * 1000

    raw_output = response.message.content or ""
    has_leak = bool(_THINK_PATTERN.search(raw_output))
    cleaned = _strip_think_blocks(raw_output).strip()

    # TTFT ≈ prompt eval duration. Both fields are in nanoseconds.
    prompt_eval_ns = getattr(response, "prompt_eval_duration", 0) or 0
    eval_count = getattr(response, "eval_count", 0) or 0

    return Result(
        model=model,
        sample_idx=-1,
        raw_output=raw_output,
        cleaned_output=cleaned,
        has_think_leak=has_leak,
        exact_match=cleaned == sample.expected,
        word_f1=word_f1(cleaned, sample.expected),
        norm_edit_distance=normalized_edit_distance(cleaned, sample.expected),
        ttft_ms=prompt_eval_ns / 1_000_000,
        total_ms=total_ms,
        eval_tokens=eval_count,
    )


import re  # noqa: E402

_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def warmup(client: ollama.Client, model: str) -> None:
    try:
        client.chat(
            model=model,
            messages=[{"role": "user", "content": "."}],
            keep_alive="24h",
            options={"num_predict": 1, "temperature": 0},
            think=False,
        )
    except Exception as e:
        print(f"  warmup failed for {model}: {e}", file=sys.stderr)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def print_summary(all_results: dict[str, list[Result]]) -> None:
    print()
    header = (
        f"{'model':<36} {'exact':>7} {'F1':>6} {'edit':>6} "
        f"{'TTFT_med':>9} {'tot_med':>9} {'tot_p95':>9} {'leaks':>6}"
    )
    print(header)
    print("-" * len(header))
    for model, results in all_results.items():
        if not results:
            continue
        exact = sum(1 for r in results if r.exact_match) / len(results)
        f1 = statistics.mean(r.word_f1 for r in results)
        ed = statistics.mean(r.norm_edit_distance for r in results)
        ttft = statistics.median(r.ttft_ms for r in results)
        tot_med = statistics.median(r.total_ms for r in results)
        tot_p95 = percentile([r.total_ms for r in results], 0.95)
        leaks = sum(1 for r in results if r.has_think_leak)
        print(
            f"{model:<36} {exact:>7.1%} {f1:>6.3f} {ed:>6.3f} "
            f"{ttft:>8.1f}ms {tot_med:>8.1f}ms {tot_p95:>8.1f}ms {leaks:>6}"
        )


def print_per_category(samples: list[Sample], all_results: dict[str, list[Result]]) -> None:
    """Per-model, per-category F1 / exact-match / sample count.

    A model with high aggregate F1 that bombs one category (e.g. self-correction)
    loses signal in the overall row — print this block to surface it.
    """
    categories: list[str] = []
    seen: set[str] = set()
    for s in samples:
        if s.category not in seen:
            seen.add(s.category)
            categories.append(s.category)
    for model, results in all_results.items():
        print(f"\n=== {model} per-category ===")
        max_cat = max(len(c) for c in categories)
        for cat in categories:
            cat_results = [r for r, s in zip(results, samples, strict=True) if s.category == cat]
            if not cat_results:
                continue
            n = len(cat_results)
            f1 = statistics.mean(r.word_f1 for r in cat_results)
            ed = statistics.mean(r.norm_edit_distance for r in cat_results)
            exact = sum(1 for r in cat_results if r.exact_match) / n
            print(f"  {cat:<{max_cat}}  F1={f1:.3f}  edit={ed:.3f}  exact={exact:>5.1%}  n={n}")


def print_per_sample(samples: list[Sample], all_results: dict[str, list[Result]]) -> None:
    print()
    print("=== per-sample outputs ===")
    for i, sample in enumerate(samples):
        print(f"\n[{i}] raw     : {sample.raw}")
        print(f"    expected: {sample.expected}")
        for model, results in all_results.items():
            r = results[i]
            tag = " [LEAK]" if r.has_think_leak else ""
            mark = "✓" if r.exact_match else " "
            print(f"  {mark} {model:<32} {r.cleaned_output}{tag}")


def write_csv(path: Path, samples: list[Sample], all_results: dict[str, list[Result]]) -> None:
    """Per-sample CSV with a blank manual_score column for hand-grading."""
    fieldnames = [
        "prompt_version",
        "sample_idx",
        "category",
        "model",
        "raw",
        "expected",
        "app_context",
        "output",
        "exact_match",
        "word_f1",
        "norm_edit_distance",
        "ttft_ms",
        "total_ms",
        "eval_tokens",
        "has_think_leak",
        "manual_score",
        "manual_notes",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, sample in enumerate(samples):
            for model, results in all_results.items():
                r = results[i]
                w.writerow(
                    {
                        "prompt_version": PROMPT_VERSION,
                        "sample_idx": i,
                        "category": sample.category,
                        "model": model,
                        "raw": sample.raw,
                        "expected": sample.expected,
                        "app_context": sample.app_context,
                        "output": r.cleaned_output,
                        "exact_match": r.exact_match,
                        "word_f1": f"{r.word_f1:.3f}",
                        "norm_edit_distance": f"{r.norm_edit_distance:.3f}",
                        "ttft_ms": f"{r.ttft_ms:.1f}",
                        "total_ms": f"{r.total_ms:.1f}",
                        "eval_tokens": r.eval_tokens,
                        "has_think_leak": r.has_think_leak,
                        "manual_score": "",
                        "manual_notes": "",
                    }
                )
    print(f"\nCSV written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        default="tests/eval_samples.jsonl",
        help="Path to JSONL eval samples file",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more Ollama model tags. Pin exact tags for reproducibility.",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument(
        "--check-thinking",
        action="store_true",
        help="Print raw outputs and per-sample diffs to verify think=False is honored.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Write per-sample results to CSV (with blank manual_score column).",
    )
    args = parser.parse_args()

    samples = load_samples(Path(args.samples))
    if not samples:
        print(f"No samples found in {args.samples}", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {len(samples)} samples from {args.samples}", file=sys.stderr)
    print(f"Prompt version: {PROMPT_VERSION}", file=sys.stderr)

    client = ollama.Client(host=args.ollama_url)
    all_results: dict[str, list[Result]] = {}

    for model in args.models:
        print(f"\n=== {model} ===", file=sys.stderr)
        warmup(client, model)
        results: list[Result] = []
        for i, sample in enumerate(samples):
            try:
                r = run_sample(client, model, sample)
                r.sample_idx = i
                results.append(r)
                if args.check_thinking and r.has_think_leak:
                    leak_excerpt = r.raw_output[:240].replace("\n", " ")
                    print(f"  [LEAK] sample {i}: {leak_excerpt!r}", file=sys.stderr)
            except ollama.ResponseError as e:
                print(f"  sample {i}: ResponseError {e}", file=sys.stderr)
        all_results[model] = results

    print_summary(all_results)
    print_per_category(samples, all_results)
    if args.check_thinking:
        print_per_sample(samples, all_results)
    if args.csv_out:
        write_csv(args.csv_out, samples, all_results)


if __name__ == "__main__":
    main()
