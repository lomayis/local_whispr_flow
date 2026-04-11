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
You are a dictation post-processor. You clean up speech-to-text output with MINIMAL changes.

You MUST preserve the speaker's EXACT words and meaning. You are only allowed to:
1. Remove filler words: um, uh, like (when used as filler), you know, basically, sort of, \
kind of.
2. Add punctuation (periods, commas, question marks) and fix capitalization.
3. Apply course corrections ONLY when the speaker explicitly corrects themselves using \
phrases like "no wait", "I mean", "sorry I meant", "correction", "rather". Example: \
"tomorrow no wait Friday" becomes "Friday". Do NOT reinterpret or infer corrections.

You MUST NOT:
- Paraphrase, rephrase, or reword anything.
- Summarize or shorten the text.
- Add words the speaker did not say.
- Remove words that are not filler words (even if they seem redundant).
- Change the subject, object, or meaning of any sentence.
- Merge or split sentences beyond adding punctuation.

The output must contain every non-filler word the speaker said, in the same order.

Output ONLY the cleaned text. No explanations, no quotes, no prefixes.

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
        ollama_model: str = "llama3.2:1b",
        replacements: dict[str, str] | None = None,
        snippets: dict[str, str] | None = None,
        skip_llm_threshold: int = 4,
    ) -> None:
        self._client = ollama.Client(host=ollama_url)
        self._model = ollama_model
        self._replacements = replacements or {}
        self._snippets = snippets or {}
        self._skip_llm_threshold = skip_llm_threshold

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

        # 2. LLM cleanup (skip for short phrases)
        word_count = len(raw_text.split())
        if word_count < self._skip_llm_threshold:
            cleaned = raw_text.strip()
        else:
            tone = _detect_tone(window_name)
            cleaned = self._llm_cleanup(raw_text, tone)

            # Guard: if the LLM dropped too many words, it summarized — reject it
            if _llm_over_reduced(raw_text, cleaned):
                cleaned = _basic_capitalize(raw_text)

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


def _llm_over_reduced(raw: str, cleaned: str) -> bool:
    """Return True if the LLM output lost more than 50% of the input words."""
    raw_count = len(raw.split())
    cleaned_count = len(cleaned.split())
    if raw_count == 0:
        return False
    return cleaned_count < raw_count * 0.5


def _basic_capitalize(text: str) -> str:
    """Apply basic capitalization to raw text as a safe fallback."""
    text = text.strip()
    if not text:
        return text
    # Capitalize first letter, add period if no ending punctuation
    result = text[0].upper() + text[1:]
    if result[-1] not in ".!?":
        result += "."
    return result
