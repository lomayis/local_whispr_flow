"""Time the actual app's speech worker and editor with fixed public and synthetic samples."""

import argparse
import json
import statistics
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from benchmark_speech import distance, words

from whispr_flow.llm.processor import TextProcessor
from whispr_flow.transcription.whisper import Transcriber


def benchmark(asr, language, editor):
    data = Path("venv/benchmarks")
    clips = data / "clips"
    rows = json.loads((clips / "manifest.json").read_text())
    processor = TextProcessor(ollama_model=editor)
    processor.check_local_model()
    processor.process("Warm up the editor.", window_name="")
    with closing(Transcriber("turbo", device="cuda", language=language, asr=asr)) as engine:
        engine.transcribe(np.load(clips / "0.npy"))
        for i, row in enumerate(rows):
            audio = np.load(clips / f"{i}.npy")
            start = time.perf_counter()
            result = engine.transcribe(audio)
            row["ms"] = (time.perf_counter() - start) * 1000
            if asr != "whisper" and engine.engine != asr:
                raise RuntimeError("Unexpected fallback")
            row["out"] = result.text if result else ""
            if row["source"] == "synthetic":
                edited = processor.process(
                    row["out"], language=result.language if result else language, window_name=""
                )
                row["total_ms"] = (time.perf_counter() - start) * 1000
                if edited.cleanup_failed or edited.press_enter:
                    raise RuntimeError("Unexpected cleanup failure or keypress")
                row["edited"] = edited.text
    for group in ["ami", "libri", "synthetic"]:
        subset = [r for r in rows if r["source"] == group]
        errors = sum(distance(words(r["text"]), words(r["out"])) for r in subset)
        count = sum(len(words(r["text"])) for r in subset)
        ms = [r["ms"] for r in subset]
        print(
            asr,
            group,
            "word error %",
            round(100 * errors / count, 2),
            "median ms",
            round(statistics.median(ms), 1),
            "p95",
            round(np.percentile(ms, 95), 1),
        )
        if group == "synthetic":
            print(
                editor,
                "speech + cleanup median ms",
                round(statistics.median(r["total_ms"] for r in subset), 1),
            )
            for r in subset:
                print(repr(r["edited"]))
    (data / f"pipeline-{asr}-{language}-{editor}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asr", choices=["whisper", "cohere-full", "cohere-nano"])
    parser.add_argument("editor")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()
    benchmark(args.asr, args.language, args.editor)
