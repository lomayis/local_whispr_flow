"""Build the local evaluation corpus from the two public Parquet shards and eSpeak NG."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

d = Path("venv/benchmarks")
corpus = d / "clips"
corpus.mkdir(exist_ok=True, parents=True)
manifest = []


def clip(data, source, ref):
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=data,
    )
    a = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if len(a) > 25 * 16000:
        return
    index = len(manifest)
    np.save(corpus / f"{index}.npy", a)
    manifest.append(dict(source=source, text=ref, seconds=len(a) / 16000))


phrases = [
    "Please send the project update to the team tomorrow morning.",
    "Can you send that to John? No, actually, make that Sarah.",
    "Can we meet Tuesday at two? Actually, let's do Thursday at four instead.",
    "She don't like the way this looks.",
    "I went to the office yesterday to pick up the contract.",
    "Let's schedule the meeting on Friday. New paragraph. Bring the weekly report.",
    "How can I make my laptop run faster?",
    "Tell Alex I'll be in Chicago next Thursday.",
    "We need to ship the release today, no wait, tomorrow.",
    "Please buy milk, coffee and bread on your way home.",
    "This is very very important. Do not cancel the order.",
    "Could you review the pull request and check the error handling for me?",
    "Send the invoice to Alice. Sorry, I meant Bob, by Friday.",
    "I want to go to the store and then I want to pick up my laptop from the office.",
    "Where is the nearest train station?",
    "Number one check the email, number two read the report, number three send the results.",
]
for i, x in enumerate(phrases):
    clip(
        subprocess.check_output(
            [
                "espeak-ng",
                "-v",
                ["en-us", "en-gb", "en-us+f3", "en-us+m3"][i % 4],
                "-s",
                str(145 + 10 * (i % 4)),
                "--stdout",
                x,
            ]
        ),
        "synthetic",
        x,
    )

for file, group, stride in [("speech", "libri", 1), ("ami", "ami", 4)]:
    rows = pq.read_table(d / f"{file}.parquet")
    for row in rows.take(list(range(0, len(rows), stride))[:128]).to_pylist():
        clip(row["audio"]["bytes"], group, row["text"])
(corpus / "manifest.json").write_text(json.dumps(manifest))
print(len(manifest), "samples")
