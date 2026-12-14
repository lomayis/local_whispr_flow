"""Install a checksum-pinned OpenWhispr Text Edit GGUF into the local Ollama store."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

# Official OpenWhispr Text Edit v1 releases. The smallest uses Q8 per OpenWhispr.
# Only public model revision IDs and SHA-256 checksums are marked below.
MODELS = {
    "0.8": (
        "10d3c105d746f24f3ea7e18b151fef77ef62a39b",  # pragma: allowlist secret
        "Q8_0",
        # pragma: allowlist nextline secret
        "679ae96080489d6f97fd50222d59f9b25a7401973325ae383e700e127ecf989b",
    ),
    "2": (
        "c4bd05d030210d4da0389a15e17e991e0d932c1b",  # pragma: allowlist secret
        "Q4_K_M",
        # pragma: allowlist nextline secret
        "2e5df29a27a68d005b2fc32cc65c879f36b0f3cedf1d38f2e82bc838b6723f98",
    ),
    "4": (
        "eb4ff9bb5187ff4f2b29f2fd26b8d2096a773d80",  # pragma: allowlist secret
        "Q4_K_M",
        # pragma: allowlist nextline secret
        "a277a013b8861eca54726d38bb5bfa81e1f6aebeb8318e0e73cec3e9a66bdc86",
    ),
}


def install(size: str) -> None:
    env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434")
    tag = f"openwhispr-text-edit:{size}b"
    revision, quant, checksum = MODELS[size]
    if subprocess.run(["ollama", "show", tag], env=env, capture_output=True).returncode == 0:
        print(f"Already installed {tag}")
        return
    name = f"openwhispr-text-edit-{size}b"
    url = f"https://huggingface.co/OpenWhispr/{name}-GGUF/resolve/{revision}/{name}-v1-{quant}.gguf"
    print(f"Fetching {tag}", flush=True)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / "weights.gguf"
        subprocess.run(["curl", "--retry", "3", "-fsSL", url, "-o", str(path)], check=True)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError(f"Bad checksum for {tag}")
        (root / "Modelfile").write_text("FROM ./weights.gguf\nPARAMETER temperature 0\n")
        subprocess.run(["ollama", "create", tag, "-f", "Modelfile"], cwd=root, env=env, check=True)
        print(f"Installed {tag}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=MODELS)
    install(parser.parse_args().size)
