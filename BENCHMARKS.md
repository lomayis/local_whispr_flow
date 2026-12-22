# Choosing a local dictation setup

**Linux · NVIDIA CUDA · Niri on Wayland**

These timings compare models on the same machine. Actual latency depends on GPU, available memory and other workloads.

I chose **Cohere Transcribe 2 full** for speech, **Gemma 4 E4B** for cleanup and **Qwen 3.5 4B** for requests and selected-text edits. The [setup and rollback instructions](README.md#faster-speech-recognition-on-nvidia-linux) cover all three. Whisper Turbo stays cached for fallback.

## What changes when you dictate

These measurements ran the app's speech worker, silence check and editing code. The time column includes recognition and automatic editing on 16 short synthetic dictations, from already captured audio to finished text. It excludes model loading, the microphone, the key binding and the paste. Lower word error rate (WER) is better.

| Local pipeline | Meeting WER | Read speech WER | Synthetic WER | Median time |
|---|---:|---:|---:|---:|
| **Full Cohere, English + Gemma E4B** | **8.28%** | **2.77%** | **0%** | **154 ms** |
| Cohere Nano, English + Text Edit 2B | 9.17% | 3.14% | 2.30% | 87 ms |
| Previous Whisper Turbo, auto + Gemma E4B | 16.84% | 3.88% | 0% | 242 ms |

Nano with Text Edit 2B won on speed. It left “She don't” unchanged and missed the corrected recipient Sarah. Full Cohere with Gemma produced “She doesn't like the way this looks” and “Can you send that to Sarah?” It also kept the intended paragraph break, three numbered items and a correction from Tuesday at 2 to Thursday at 4.

A separate desktop check played synthetic speech into an isolated PipeWire source and used virtual keys inside nested Niri sessions with a GTK text field. The final run measured **210, 201 and 183 ms** from releasing Right Alt until visible text for a grammar correction, a changed recipient and a longer two-paragraph message. Ctrl + Right Alt answered a short question in 144 ms. The first short dictation on a cold launch took 2.37 seconds after release. Startup cost depends on model residency. The test also checked captions during speech, focus, clipboard restoration and a spoken edit of selected text.

## Speech model comparison

Each row used the same recordings, batch size one, a warmup and one timed pass. The time columns are median and 95th percentile per meeting clip. The standalone Cohere runs call TensorRT directly. The app adds the private worker connection and voice activity detection, accounting for the small change in WER and time above. Whisper uses its normal speech filter. Ribbon was measured on four CPU threads.

| Recognizer | Meeting WER | Read WER | Synthetic WER | Median | p95 |
|---|---:|---:|---:|---:|---:|
| Cohere full, English, verbatim | 8.08% | 2.77% | 0% | 26.6 ms | 33.3 ms |
| Cohere full, auto, verbatim | 8.21% | 2.77% | 0% | 26.9 ms | 33.0 ms |
| Cohere full, English, clean | 11.84% | 2.87% | 0% | 25.0 ms | 33.3 ms |
| Cohere Nano, English, verbatim | 8.97% | 3.14% | 2.30% | 12.6 ms | 16.8 ms |
| Cohere Nano, auto, verbatim | 8.76% | 3.14% | 2.87% | 12.6 ms | 16.5 ms |
| OpenWhispr Ribbon 1 Clean, hybrid int8 | 12.59% | 4.07% | 0.57% | 115.7 ms | 128.0 ms |
| Whisper Turbo, English | 16.84% | 3.88% | 0% | 81.9 ms | 96.1 ms |
| Whisper Turbo, auto | 16.84% | 3.88% | 0% | 127.5 ms | 141.6 ms |
| Whisper Large V3, auto | 19.03% | 5.73% | 0.57% | 212.1 ms | 271.5 ms |
| Whisper Base, auto | 24.37% | 8.69% | 8.05% | 46.0 ms | 72.5 ms |

The 128 [AMI meeting excerpts](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard) cover 16 speaker IDs and last 3.65–4.18 seconds. The 72 [LibriSpeech recordings](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) come from one reader and exclude clips over 25 seconds. The synthetic set uses four eSpeak NG voices. WER uses word-level edit distance divided by the total reference words, ignoring capitalization, punctuation and digit formatting for 0–10. Some meeting transcripts contain fillers. A model that removes them can score worse even if its text reads well. These small local samples cannot establish performance on another person's voice, on a Mac, or in either commercial desktop app.

## Cleanup and assistant tests

The editor test ran 26 project examples, 10 grammar examples and 10 challenges covering corrections, preservation of facts, questions and formatting. All models used the app's formatting rules and safety checks. The [OpenWhispr Text Edit models](https://huggingface.co/OpenWhispr/openwhispr-text-edit-4b-GGUF) used the [tuned transcript template](https://github.com/OpenWhispr/openwhispr/blob/main/test/fixtures/tunedCleanupPrompts.json). Exact matches are strict. A different comma or a valid alternate wording also counts as a miss.

| Editor | Exact out of 46 | Grammar out of 10 | Challenges out of 10 | Median |
|---|---:|---:|---:|---:|
| Gemma 4 E4B Q4_K_M | 34 | 10 | 10 | 105 ms |
| Qwen 3.5 9B | 31 | 8 | 10 | 142 ms |
| Qwen 3.5 4B | 27 | 8 | 10 | 107 ms |
| OpenWhispr Text Edit 4B Q4_K_M | 21 | 3 | 7 | 111 ms |
| OpenWhispr Text Edit 2B Q4_K_M | 17 | 0 | 7 | 54 ms |
| OpenWhispr Text Edit 0.8B Q8_0 | 17 | 1 | 7 | 46 ms |

For eight short questions and four selection edits, both Qwen models matched 11 of 12 references. Both gave the correct time with an extra “am”. Gemma matched 9 of 12 and made two calculation or counting errors. All three matched the four edits. Median times were 64 ms for Qwen 4B, 158 ms for Qwen 9B and 56 ms for Gemma. Longer drafts can take considerably longer. The assistant can generate text and rewrite selections. It cannot browse, send messages or launch applications.

### Restoring misheard names

This test gives Gemma 4 E4B 16 lowercase sentences with a misheard name and 14 that use similar ordinary words, such as “there is not a cloud in the sky”. The app offers only the names that sound like something in the sentence. In an earlier version, sending 150 names every time lowered the exact matches in the 46-example editor test from 34 to 31. With selection and 300 names, it matched 35.

| Gemma 4 E4B | Names restored | Ordinary sentences changed | Median |
|---|---:|---:|---:|
| Without names | 2 of 16 | 0 of 14 | 100 ms |
| With names | 14 of 16 | 0 of 14 | 108 ms |

These are typed sentences, so they measure cleanup and not speech recognition. Run it with `scripts/benchmark_models.py --names gemma4:e4b-it-q4_K_M`.

### Automatic layout and question tone

For paragraphs, 14 dictations without punctuation were cleaned and split. Seven cover one subject and seven change subject. The breaks matched exactly in 11, with one subject change missed and two extra breaks. No words changed in any of them, and the step added a median of 61 ms. Shorter dictations skip it. Run it with `scripts/benchmark_models.py --layout gemma4:e4b-it-q4_K_M`.

For questions, the tone was tuned on ten sentences from one eSpeak NG voice and tested on eight new sentences in two other voices. Each was spoken once as a statement and once as a question with the same words.

| Method | Questions marked | Statements marked by mistake |
|---|---:|---:|
| Full Cohere alone | 5 of 16 | 0 of 16 |
| With question tone | 14 of 16 | 0 of 16 |

Real speech is harder. On 176 LibriSpeech and AMI excerpts that weren't transcribed as questions, it added 13 question marks. Many of these clips stop mid-sentence, where a voice often rises because there is more to come. A person who ends statements on a rise will see the same mistake, so `--tune-questions` turns the feature off if it can't tell the two apart.

## Reproduce locally

From the project root, follow the README for Whisper Turbo, the local Ollama server and the [full](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) or [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) speech bundles. Both used [fast-gpu-asr](https://pypi.org/project/fast-gpu-asr/) 0.3.0 with TensorRT 11.5, BF16 and optimization level 3. An initial FP8 build failed and was excluded. Keep the app idle during comparisons. The setup commands need network access, FFmpeg, eSpeak NG, curl and uv.

```bash
venv/bin/python scripts/install_cohere.py full
venv/bin/python scripts/install_cohere.py nano
for size in 0.8 2 4; do venv/bin/python scripts/install_text_edit.py "$size"; done
ollama pull qwen3.5:9b
B=venv/benchmarks
mkdir -p "$B"
uv venv --python 3.12 "$B/corpus-venv"
C="$B/corpus-venv/bin/python"
uv pip install --python "$C" pyarrow==26.0.1 numpy==2.5.5 sherpa-onnx==2.0.4
curl -fsSL https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/main/clean/validation-00000-of-00001.parquet -o "$B/speech.parquet"
curl -fsSL https://huggingface.co/datasets/hf-audio/open-asr-leaderboard/resolve/de79e57adf9983993bcc72586d7313460825f5eb/ami/test-00003-of-00015.parquet -o "$B/ami.parquet"
"$C" scripts/prepare_benchmarks.py
```

The test scripts save results under the ignored `venv/benchmarks` directory. Run these commands locally after setup. For a different CUDA installation, point the Whisper command at its CUDA 12 libraries.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12
P=venv/bin/python
G=gemma4:e4b-it-q4_K_M
"$P" scripts/benchmark_pipeline.py cohere-full "$G"
"$P" scripts/benchmark_pipeline.py cohere-nano openwhispr-text-edit:2b
"$P" scripts/benchmark_pipeline.py whisper "$G" --language auto
"$P" scripts/benchmark_models.py "$G" openwhispr-text-edit:0.8b openwhispr-text-edit:2b openwhispr-text-edit:4b qwen3.5:4b qwen3.5:9b
"$P" scripts/benchmark_models.py --assistant qwen3.5:4b qwen3.5:9b "$G"
"$P" scripts/benchmark_speech.py turbo --language en
env -u LD_LIBRARY_PATH venv/cohere/runtime/bin/python scripts/benchmark_speech.py cohere-full --language en
```

For other rows, substitute the cached Whisper sizes `base` and `large-v3`, use `cohere-nano`, omit `--language en` for auto detection or add `--mode clean` for Cohere. For Ribbon, unpack the [hybrid int8 archive](https://huggingface.co/OpenWhispr/ribbon-1/tree/54e728bc1eaa755c71c825240fd751088f534d08/onnx) into `venv/benchmarks/ribbon-1` and run `venv/benchmarks/corpus-venv/bin/python scripts/benchmark_speech.py ribbon`.
