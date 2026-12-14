"""Build an optional offline Cohere Transcribe 2 engine for this NVIDIA GPU."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Only model data is downloaded. TensorRT engines are generated on this machine.
# Only public model revision IDs and SHA-256 checksums are marked below.
REVISIONS = {
    "full": (
        "9a3e4a35285e4d7a390bd632bc6a90c871fc7531",  # pragma: allowlist secret
        # pragma: allowlist nextline secret
        "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
    ),
    "nano": (
        "6ae4cfe3a74eb329fc34d991e52fc027d0210ff7",  # pragma: allowlist secret
        # pragma: allowlist nextline secret
        "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
    ),
}


def install(size: str) -> None:
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Use venv/bin/python to run this installer.")
    root = Path(sys.prefix) / "cohere"
    root.mkdir(exist_ok=True)
    output = root / size
    if output.exists():
        print(f"Already present at {output}. Leaving existing files untouched.")
        return

    runtime = root / "runtime"
    python = runtime / "bin/python"
    if not python.exists():
        subprocess.run(["uv", "venv", "--python", sys.executable, runtime], check=True)
    install_cmd = ["uv", "pip", "install", "--python", python]
    subprocess.run(
        [*install_cmd, "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.15.0+cpu"],
        check=True,
    )
    subprocess.run([*install_cmd, "fast-gpu-asr==0.3.0", "tensorrt-cu13==11.5.0.63"], check=True)

    name = "cohere-transcribe-2.0" + ("-nano" if size == "nano" else "")
    revision, checksum = REVISIONS[size]
    with tempfile.TemporaryDirectory(dir=root) as staging:
        source = Path(staging) / "weights"
        source.mkdir()
        for filename in (
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "tokenizer.json",
            "model.safetensors",
        ):
            url = f"https://huggingface.co/CohereLabs/{name}/resolve/{revision}/{filename}"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", url, "-o", source / filename], check=True
            )
        with (source / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError("Cohere weight checksum failed")

        bundle = Path(staging) / "bundle"
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TMPDIR=staging,
            OMP_NUM_THREADS="3",
            OPENBLAS_NUM_THREADS="1",
            CUPY_CACHE_DIR=str(root / "cupy"),
        )
        env.pop("LD_LIBRARY_PATH", None)
        subprocess.run(
            [
                python,
                "-m",
                "fast_gpu_asr.export.export_cohere",
                "--model-dir",
                source,
                "--output-dir",
                bundle,
                "--batch-size",
                "1",
                "--decoder-batch-size",
                "1",
                "--precision",
                "bf16",
                "--optimization-level",
                "3",
            ],
            env=env,
            check=True,
        )
        bundle.rename(output)
    print(f"Installed {output}. Set WHISPR_ASR=cohere-{size} in .env and restart.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=REVISIONS)
    install(parser.parse_args().size)
