"""Text cleanup and transformation via Ollama."""

import re
from dataclasses import dataclass

import ollama

from whispr_flow.output.window import get_active_window_name

# Patterns that indicate a formal context (email clients, compose windows)
_FORMAL_PATTERNS = re.compile(
    r"thunderbird|evolution|geary|mailspring|compose|new message|gmail|outlook|proton",
    re.IGNORECASE,
)

# Patterns that indicate a casual context (chat apps)
_CASUAL_PATTERNS = re.compile(
    r"slack|discord|telegram|signal|element|irc|weechat|hexchat|pidgin|whatsapp",
    re.IGNORECASE,
)

_ENTER_SUFFIX = re.compile(r"\s*press enter\.?$", re.IGNORECASE)

_SYSTEM_PROMPT_TEMPLATE = """\
You are a dictation post-processor. Your ONLY job is to clean up speech-to-text output.

Rules:
1. Remove filler words: um, uh, like (when used as filler), you know, basically, actually, \
sort of, kind of, I mean, right, so (when used as filler at start of sentence).
2. Add proper punctuation and capitalization.
3. Apply course corrections: if the speaker corrects themselves (e.g. "tomorrow, no wait, \
Friday"), output only the correction ("Friday"). Look for patterns like "no wait", "I mean", \
"sorry", "actually", "correction", "rather" that signal self-correction.
4. Do NOT add, remove, or change the meaning of the content. Do NOT summarize. Do NOT \
add greetings, sign-offs, or any text the speaker did not say.
5. Output ONLY the cleaned text. No explanations, no quotes, no prefixes.

{tone_instruction}"""

_FORMAL_TONE = """\
Tone: formal. Use complete sentences, proper grammar, and professional language. \
Expand contractions (don't → do not). Avoid slang."""

_CASUAL_TONE = """\
Tone: casual. Keep it natural and conversational. Contractions are fine. \
Match how people write in chat apps — concise, relaxed."""

_NEUTRAL_TONE = """\
Tone: neutral. Use standard grammar and punctuation. Neither overly formal nor too casual."""

_COMMAND_SYSTEM_PROMPT = """\
You are a text transformation assistant. The user has highlighted some text and given a \
spoken instruction for how to change it.

Rules:
1. Apply the instruction to the provided text.
2. Output ONLY the transformed text. No explanations, no quotes, no prefixes like \
"Here is the result:".
3. Preserve the original formatting (line breaks, indentation) unless the instruction \
specifically asks to change it.
4. If the instruction is unclear, make your best interpretation and apply it."""


@dataclass(frozen=True)
class ProcessedText:
    text: str
    press_enter: bool
    window_name: str


class TextProcessor:
    """Cleans up raw transcription using Ollama and applies local transforms."""

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "llama3.2:3b",
        replacements: dict[str, str] | None = None,
        snippets: dict[str, str] | None = None,
    ) -> None:
        self._client = ollama.Client(host=ollama_url)
        self._model = ollama_model
        self._replacements = replacements or {}
        self._snippets = snippets or {}

    def process(self, raw_text: str) -> ProcessedText:
        """Process raw transcription into cleaned output.

        Pipeline:
        1. Check for snippet match (exact trigger → return snippet value)
        2. Detect active window for context-aware tone
        3. Send to Ollama for cleanup (fillers, punctuation, corrections)
        4. Apply dictionary replacements
        5. Check for "press enter" voice command
        """
        window_name = get_active_window_name()

        # 1. Snippet match — if the entire input matches a trigger, return the value
        snippet_value = self._match_snippet(raw_text)
        if snippet_value is not None:
            return ProcessedText(text=snippet_value, press_enter=False, window_name=window_name)

        # 2. LLM cleanup
        tone = _detect_tone(window_name)
        cleaned = self._llm_cleanup(raw_text, tone)

        # 3. Dictionary replacements
        cleaned = self._apply_replacements(cleaned)

        # 4. Check for "press enter" command
        press_enter = False
        if _ENTER_SUFFIX.search(cleaned):
            cleaned = _ENTER_SUFFIX.sub("", cleaned).rstrip()
            press_enter = True

        return ProcessedText(text=cleaned, press_enter=press_enter, window_name=window_name)

    def transform(self, selected_text: str, instruction: str) -> str:
        """Transform highlighted text according to a spoken instruction.

        Used by command mode. Sends the selected text and instruction to Ollama
        with a transformation-specific system prompt.

        Returns the transformed text, or the original on failure.
        """
        user_message = f"Text to transform:\n{selected_text}\n\nInstruction: {instruction}"
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": _COMMAND_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            result = response.message.content.strip()
            return result if result else selected_text
        except ollama.ResponseError:
            return selected_text

    def _match_snippet(self, raw_text: str) -> str | None:
        """Check if raw text matches a snippet trigger (case-insensitive)."""
        normalized = raw_text.strip().lower()
        # Strip trailing punctuation that whisper might add
        normalized = normalized.rstrip(".,!?;:")
        return self._snippets.get(normalized)

    def _llm_cleanup(self, text: str, tone_instruction: str) -> str:
        """Send text through Ollama for cleanup."""
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(tone_instruction=tone_instruction)
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
            )
            result = response.message.content.strip()
            return result if result else text
        except ollama.ResponseError:
            # If Ollama is down or model not found, return the raw text
            return text

    def _apply_replacements(self, text: str) -> str:
        """Apply dictionary replacements (case-insensitive word boundary match)."""
        for source, target in self._replacements.items():
            pattern = re.compile(re.escape(source), re.IGNORECASE)
            text = pattern.sub(target, text)
        return text


def _detect_tone(window_name: str) -> str:
    """Pick a tone instruction based on the active window name."""
    if _FORMAL_PATTERNS.search(window_name):
        return _FORMAL_TONE
    if _CASUAL_PATTERNS.search(window_name):
        return _CASUAL_TONE
    return _NEUTRAL_TONE
