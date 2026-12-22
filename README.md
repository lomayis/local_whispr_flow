# Whispr Flow

Local Linux dictation for Niri on Wayland and for X11. Focus a text field and **hold Right Alt**. Speak when the small black waveform appears. **Release Right Alt** to insert the cleaned text at your cursor.

For example, say “Um, please schedule the meeting for Tuesday. No wait, Friday. New paragraph. Bring the weekly report.” The result is

> Please schedule the meeting for Friday.
>
> Bring the weekly report.

## Using it on Niri

Right Alt is the only key you need. Left Alt keeps working normally. The app starts on the first hold, then stays ready with the microphone off between recordings. The waveform disappears after processing. A second hold within five seconds in the same window continues with a space.

While you speak, the latest two lines appear above the waveform. Draft words can change as you speak. Only the final edit reaches your text field when you release Right Alt. Pausing lets the app start cleanup early. If you resume, it verifies the transcript again before pasting.

The caption and waveform let clicks pass through and never take keyboard focus. The caption is visible to anyone who can see your screen. Set `WHISPR_LIVE_PREVIEW=0` to keep only the waveform. If GTK layer shell is unavailable, the app uses desktop notifications without captions. Set `WHISPR_INDICATOR=0` to use notifications instead.

### Optional shortcuts

| Shortcut | Action |
|---|---|
| Ctrl + Right Alt | Hold Ctrl first, hold Right Alt and speak a question or drafting request. Release to insert the answer |
| Ctrl+Alt+Space | Start dictation, then stop and insert |
| Ctrl+Alt+Escape | Cancel recording or discard a pending result |
| Ctrl+Alt+H | Toggle hands-free dictation. Pauses split speech into segments |
| Ctrl+Alt+C | Select text first. Press once, speak an edit such as “make this shorter”, then press again |
| Ctrl+Alt+V | Insert the last transcript again |
| Ctrl+Alt+F | Fix the last dictation and learn corrected names |

**Dictate or ask.** Right Alt by itself types “What is the capital of France?” Hold Ctrl first and then Right Alt to get “Paris” instead. The waveform turns light blue when you ask or edit. To revise a selection, use Ctrl+Alt+C and say “Make this more concise” or “Turn this into a checklist.” The assistant can answer, draft, translate and rewrite text. It has no web or desktop tools and never sends a message. Its output goes into the focused app for review.

Keep the destination focused until the indicator disappears. If focus changes during processing, use **Ctrl+Alt+V** to recover an ordinary dictation. Snippets are cancelled if the app detects a focus change. In supported fields, the app also checks the caret and selection inside the window. Other destinations only get the window check. Selection edits require the app to expose its primary selection.

Wayland paste uses `wl-clipboard` and the compositor's virtual keyboard protocol. It sends Ctrl+V in most apps and Ctrl+Shift+V in recognized terminals. The clipboard is temporarily replaced, marked sensitive, and restored if unchanged. Restoration preserves one format, preferring plain text. Rich formatting may be lost and clipboard managers may keep a copy. Apps with custom shortcuts, password fields, and apps that block paste may require different handling.

## Set up a new checkout

Use Python 3.12 or newer, PortAudio, and a local Ollama server. CUDA is optional. On Fedora with Niri, install the desktop prerequisites and create the environment.

```bash
sudo dnf install python3.12 portaudio wl-clipboard libnotify gtk-layer-shell python3-gobject python3-cairo
python3.12 -m venv venv
venv/bin/python -m pip install -e '.[dev]'
cp -n .env.example .env
```

Download the weights once on a connected machine, or transfer the cached weights from another machine. For a CUDA desktop, set `WHISPR_MODEL_SIZE=turbo` in `.env` and use the following commands. For a smaller CPU setup, substitute `base` for `turbo` in both places.

```bash
venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("turbo")'
ollama pull gemma4:e4b-it-q4_K_M
ollama pull qwen3.5:4b  # Optional assistant, enable OLLAMA_ASSISTANT_MODEL=qwen3.5:4b in .env
./run.sh --doctor
python3 scripts/install_niri.py
./run.sh
```

To enable the assistant, set `OLLAMA_ASSISTANT_MODEL=qwen3.5:4b` in `.env` before starting. On X11, Ctrl+Alt+A toggles the assistant. Other Wayland compositors can bind `run.sh assistant` to a key. The Niri-specific `assistant-hold` action uses the same release detection as Right Alt.

The Niri installer validates a copy of your config and saves a timestamped backup before updating the keyboard and shortcut sections. It targets the default single US layout with an empty `xkb {}` block. It leaves custom keyboard configurations alone. If you move the checkout, update the launcher paths in `~/.config/niri/config.kdl`.

Niri 26.04 exposes a press binding but no release binding. The installer dedicates Right Alt using XKB's `grp:switch` with two identical US layouts. The `Mode_switch` binding starts recording. While recording, the app checks the active layout over Niri IPC to detect release. It never needs access to raw keyboard devices. To undo this, restore the prior `xkb {}` block and remove the Whispr Flow `Mode_switch` and `Ctrl+Mode_switch` lines. The optional bindings can be removed independently.

On other Wayland compositors, bind the commands below to global shortcuts. Disable key repeat. Use `hold` and `release` only if separate press and release bindings are supported. For compositors without the virtual keyboard protocol, `OUTPUT_METHOD=ydotool` requires a working ydotoold socket. The focus check on Wayland currently uses Niri IPC.

On X11, install `xdotool` and `xclip`, then run `./run.sh`. Right Alt is hold-to-talk, Ctrl+Alt+Space toggles recording, and double-tapping it toggles hands-free mode. Edit the `HOTKEY_*` variables in `.env` for X11. The tray is optional.

## Faster speech recognition on NVIDIA Linux

The [local benchmark](BENCHMARKS.md) compares six speech models and six editors. In these tests, full Cohere Transcribe 2 with Gemma 4 E4B gave the best combination of accuracy and responsiveness. Qwen 3.5 4B handles explicit requests and edits. To build the selected engine on a compatible CUDA 13 desktop, install `uv` and `curl`, cache Whisper Turbo as above, then run the installer from the project root. It creates an isolated TensorRT environment in `venv/cohere`, verifies the model weights and builds engines for the local GPU. Allow several minutes and about 25 GB of free disk space for the build.

```bash
venv/bin/python scripts/install_cohere.py full
```

Set these values in `.env` and restart the app.

```dotenv
WHISPR_ASR=cohere-full
WHISPR_MODEL_SIZE=turbo
WHISPR_LANGUAGE=en
OLLAMA_MODEL=gemma4:e4b-it-q4_K_M
OLLAMA_ASSISTANT_MODEL=qwen3.5:4b
```

Run `./run.sh --doctor` to check the chosen engine. Use `./run.sh quit` when idle, then `./run.sh` to start with the new settings. Loading the speech model takes several seconds on a cold launch. The app stays ready until you quit. Ollama can unload idle models after ten minutes and the app starts warming them when you speak again.

* For lower GPU usage, run `venv/bin/python scripts/install_cohere.py nano` and set `WHISPR_ASR=cohere-nano`. If a worker fails, the app retries locally with the configured Whisper model. No audio files or network listener are needed for the worker.
* For the previous multilingual setup, set `WHISPR_ASR=whisper` and `WHISPR_LANGUAGE=auto`. Clear `OLLAMA_ASSISTANT_MODEL` to use the original editor for selection edits and turn off question answering.
* The Cohere runtime returns text without a detected language tag. Use `en` for English commands and layout rules. With Cohere in `auto`, speech recognition and model cleanup still work, but language-specific commands are disabled. Dictionary replacements and snippets work with either engine. Only Whisper uses dictionary terms as recognition hints.

## Local processing and personalization

* Whisper loads the cached model or a local model directory and retries on CPU if CUDA is unavailable. The app never downloads missing weights during dictation.
* On Wayland, the live preview uses a rolling window of up to 12 seconds of audio. It aims to refresh every 160 ms with Cohere, 320 ms with CUDA Whisper and 900 ms on CPU. Slow decodes skip intermediate updates. A full-quality pass at a pause can be reused, and any remaining speech is finalized on release. Cancellation discards the draft and any pending paste.
* The local editor corrects grammar, obvious misheard words, false starts and mid-sentence changes. For example, “Can you send that to John? No, actually, make that Sarah” becomes “Can you send that to Sarah?” Corrections apply to the current recording. To change text that's already been inserted, use the selection shortcut.
* By default, cleanup runs on phrases of two or more words, including list entries and text with spoken punctuation. Single words and exact snippets stay literal. Set `WHISPR_SKIP_LLM_THRESHOLD=0` to include individual words.
* Text cleanup uses loopback Ollama. The app rejects remote URLs and cloud model tags. It checks for installed model weights before submitting text. If a correction fails, it warns you, inserts the basic formatting and tries again on the next recording. Set `OLLAMA_MODEL=` to disable automatic model cleanup. Explicit edits can still use `OLLAMA_ASSISTANT_MODEL`.
* The app keeps no audio or transcript history. The most recent result stays in memory until replaced or the process exits. There are two optional exceptions: the sentences you record with `--tune-questions`, and, with `WHISPR_SAVE_CORRECTIONS=1`, each dictation you fix with Ctrl+Alt+F. Both stay on this computer. Desktop status messages omit transcripts. The destination app and clipboard manager have their own storage policies.
* In English, try “new line”, “new paragraph”, “comma”, “question mark”, repeated “bullet point” cues, or “number one … number two …”. Saying **press enter** at the end of a dictation sends the Enter key and can submit a message or terminal command.
* Longer dictations get a new paragraph where the subject changes, and items you count off (“first … second … third …”) become a numbered list. The paragraph step only picks sentence numbers, so it can't change your words. Layout you speak yourself takes priority. Terminals are left out by default, because some terminal apps hide a multi-line paste. Claude Code, for example, shows “[Pasted text #1 +4 lines]”. Set `WHISPR_AUTO_FORMAT_TERMINALS=1` to include them, or `WHISPR_AUTO_FORMAT=0` to turn automatic layout off.
* A dictation that ends as a statement gets a question mark if your voice clearly rises and the wording could be a question, as in “You're coming tomorrow?” This checks only the last sentence, in English. It ignores instructions, thanks, sentences about yourself and long sentences. To fit it to your voice, run `./run.sh --tune-questions` and read ten short sentences twice. Those recordings stay in `~/.local/share/whispr-flow/tone`. Saying “question mark” or “period” always wins. Set `WHISPR_QUESTION_TONE=0` to turn it off.
* The model can make mistakes, especially with names, numbers and ambiguous corrections. Set `WHISPR_LANGUAGE=en` for English-only use if short clips are misidentified. See [.env.example](.env.example) for microphone and model settings.

## Personalize dictation

**Teach a spelling.** Select the correctly written name, hold **Ctrl + Right Alt** and say “Remember this spelling for super base.” Release to save it without replacing the selection. You can also say “Remember spelling super base as Supabase” if speech recognition can distinguish the two forms. Regular Right Alt dictation never executes a teaching command.

**Fix the last dictation.** Press **Ctrl+Alt+F** in any app, including terminals. Correct the text in the window, then press Ctrl+Enter to save or Esc to cancel. The app can't change text that's already in your document, so use Ctrl+Alt+V to insert the corrected version. Dictations that used a snippet or went to a password manager are never kept for fixing.

Names you correct are learned right away. If you change “cloud” to “Claude”, the cleanup model learns that Claude can be misheard as “cloud” and uses the sentence to choose, so “cloud storage” stays as it is. It skips grammar fixes, rewrites and names that don't sound like the original word. It also skips a single new word at the start of a sentence, because the capital letter there doesn't show that it's a name. Use `--learn` for those.

To build a set of examples of your own voice, set `WHISPR_SAVE_CORRECTIONS=1` in `.env` and restart. Each fix then saves the recording, what was heard, what was inserted and your correction in `~/.local/share/whispr-flow/corrections`. Only your user account can read the files. It never saves the window title, or any dictation you didn't fix. Fixing the same dictation again replaces its example. Delete files from that folder whenever you like. `WHISPR_CORRECTIONS_PATH` changes the location.

**Learn from edits.** In a supported text field, correct a spelling within 30 seconds after dictating. Leave the edit in place for about two seconds. Make the same correction on a second dictation in the same session to save it. The first example stays in memory. The app checks only the inserted range, stopping when you switch fields or windows, start another dictation or change unrelated text. It skips snippets, selection replacements, assistant output, hands-free mode and dictations that send Enter. It ignores numbers and broad rewrites, and can miss ambiguous edits.

The learned file at `~/.config/whispr-flow/learned.yml` contains short spelling pairs and corrected names. Entries under `replacements` always apply. Entries under `names` are hints for the cleanup model. `--forget` accepts a spelling, a name or one way it was misheard. It is created with owner-only permissions. Manage individual spellings from the checkout with these commands.

```bash
./run.sh --learn "super base" "Supabase"
./run.sh --forget "super base"
```

**Set manual preferences.** Use `~/.config/whispr-flow/dictionary.yml` for exact spellings. Longer matches win. For the same phrase your manual entries override learned and project vocabulary. Changes to dictionary, learned and snippet files apply on the next recording. Restart to refresh Whisper's startup recognition hints.

The local cleanup model also sees names from your dictionary and learned files, but only those that sound like something in the current dictation. The OpenWhispr Text Edit models use a fixed prompt and don't get these hints.

```yaml
replacements:
  whispr flow: Wispr Flow
  postgres: PostgreSQL
acronyms:
  - API
  - CUDA
```

**Project vocabulary.** When a developer window's title or working directory identifies a Git repository under `~/Projects` or `~/Code`, the app builds a local list of filenames, symbols and dependencies. For example, “get user by ID” can become `getUserById`, and “auth service dot T S” can become `authService.ts`. Ambiguous spellings are skipped. Indexing runs in the background, so the first short dictation may finish before it is ready. The latest index stays in memory for reuse and refreshes after a minute of use.

The scan checks up to 2,500 tracked paths, reads up to 3 MB of recognized source and manifest files, and skips hidden paths, symlinks and common generated directories. It never runs project code. Set `WHISPR_PROJECT_ROOTS` to a colon-separated list of project folders, or `WHISPR_PROJECT_DIR` to use one repository across apps.

**Cursor context.** In ordinary dictation the app uses the window title and, when available, up to 256 characters before and 128 after the insertion point. This helps with nearby name spellings, spaces, sentence casing and duplicate punctuation. The surrounding text stays in memory and is excluded from model prompts. Field checks and learning use Linux accessibility via system Python, PyGObject and AT-SPI 2. Terminals and recognized password fields are excluded from field reading. Apps that hide the focused field still support manual vocabulary, snippets and normal paste.

To disable individual features, set `WHISPR_AUTO_LEARN=0`, `WHISPR_FIELD_CONTEXT=0` or `WHISPR_PROJECT_VOCABULARY=0` in `.env` and restart. Turn off both field context and automatic learning to disable accessibility reads entirely. Disabling learning keeps previously saved spellings.

**Voice snippets.** Try “insert today's date”, “insert tomorrow's date”, “insert current time”, “insert current year” or “insert clipboard”. Standalone phrases like “today's date” also work. Inside a sentence, include “insert”, as in “The deadline is insert tomorrow's date.” Clipboard expansion always requires the explicit built-in phrase or a configured template that requests it.

Define your own in `~/.config/whispr-flow/snippets.yml`.

```yaml
variables:
  first_name: Sam
  email: sam@example.com
snippets:
  signature: "Best regards,\n{{first_name}}"
  my email: "{{email}}"
  daily update: "Update for {{date}}\n\nCompleted\n- \n\nNext\n- "
```

Templates support `{{date}}`, `{{iso_date}}`, `{{tomorrow}}`, `{{weekday}}`, `{{year}}`, `{{time}}`, `{{clipboard}}` and locally defined variables. Only placeholders go through cleanup. Values expand once at delivery. A missing or empty value cancels insertion. Clipboard templates require interactive dictation. Expanded text can appear in paste-last memory, your clipboard manager and the destination app.

## Diagnostics and controls

```bash
./run.sh --doctor                 # Check devices, output and a sample grammar correction without recording
./run.sh --transcribe sample.wav  # Print cleaned text without pasting
venv/bin/python -m sounddevice    # List microphone indices for AUDIO_DEVICE_INDEX
./run.sh --tune-questions         # Fit the question tone to your voice
./run.sh status
./run.sh cancel
./run.sh quit                     # Restart after changing .env
```

The other session commands are `toggle`, `hands-free`, `command`, `assistant`, `paste`, `fix`, `hold`, `release` and `stop`. Commands use a private per-user Unix socket. Launch `./run.sh` in a terminal to see state changes.

## Development

Run the full test suite from a desktop with X11 or XWayland for the pynput tests and access to local Unix sockets.

```bash
venv/bin/python -m pytest -q
venv/bin/ruff check src tests scripts/install_niri.py
venv/bin/ruff format --check src tests scripts/install_niri.py
```

## License

MIT
