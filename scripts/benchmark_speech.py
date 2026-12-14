"""Score local ASR on a directory of 16 kHz mono float32 .npy clips and manifest.json."""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np


def words(text):
    text = text.casefold().replace("\u2019", "'")
    for n, name in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    ):
        text = re.sub(rf"\b{n}\b", name, text)
    return re.findall(r"[a-z0-9]+", text.replace("'", ""))


def distance(reference, predicted):
    last = list(range(len(predicted) + 1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(predicted, 1):
            row.append(min(row[-1] + 1, last[j] + 1, last[j - 1] + (a != b)))
        last = row
    return last[-1]


def load_engine(name, directory, language, mode):
    if name.startswith("ribbon"):
        import sherpa_onnx

        model = next((directory / "ribbon-1").glob("sherpa-onnx-ribbon-1-clean-*"))
        engine = sherpa_onnx.OfflineRecognizer.from_transducer(
            **{n: str(model / f"{n}.int8.onnx") for n in ("encoder", "decoder", "joiner")},
            tokens=str(model / "tokens.txt"),
            num_threads=4,
            provider="cpu",
            model_type="nemo_transducer",
        )

        def ribbon(audio):
            stream = engine.create_stream()
            stream.accept_waveform(16000, audio)
            engine.decode_stream(stream)
            return stream.result.text

        return ribbon
    if name.startswith("cohere"):
        from fast_gpu_asr import CohereASR

        engine = CohereASR(directory.parent / "cohere" / name.removeprefix("cohere-"))
        return lambda audio: engine([audio], language=language, transcript_mode=mode)[0]

    from whispr_flow.transcription.whisper import Transcriber

    engine = Transcriber(name, device="cuda", language=language)

    def whisper(audio):
        result = engine.transcribe(audio)
        return result.text if result else ""

    return whisper


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine")
    p.add_argument("--directory", type=Path, default=Path("venv/benchmarks"))
    p.add_argument("--language", default="auto")
    p.add_argument("--mode", choices=["verbatim", "clean"], default="verbatim")
    args = p.parse_args()
    label = args.engine
    if args.language != "auto":
        label += "-" + args.language
    if args.mode != "verbatim":
        label += "-" + args.mode
    root = args.directory
    clips = root / "clips"
    rows = json.loads((clips / "manifest.json").read_text())
    decode = load_engine(args.engine, root, args.language, args.mode)
    decode(np.load(clips / "0.npy"))
    for i, row in enumerate(rows):
        audio = np.load(clips / f"{i}.npy")
        start = time.perf_counter()
        result = decode(audio)
        row["ms"] = round((time.perf_counter() - start) * 1000, 1)
        row["out"] = result
        ref = words(row["text"])
        row["errors"] = distance(ref, words(result))
        row["words"] = len(ref)
    for source in sorted({r["source"] for r in rows}):
        tests = [r for r in rows if r["source"] == source]
        wer = 100 * sum(r["errors"] for r in tests) / sum(r["words"] for r in tests)
        times = [r["ms"] for r in tests]
        print(
            label,
            source,
            len(tests),
            "WER %",
            round(wer, 2),
            "median ms",
            round(statistics.median(times), 1),
            "p95",
            round(np.percentile(times, 95), 1),
            flush=True,
        )
    (root / f"{label}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
