"""Offline vocabulary, focused-field, and voice template behavior."""

import subprocess
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from whispr_flow.config.settings import Settings
from whispr_flow.llm.processor import TextProcessor
from whispr_flow.output.window import Window
from whispr_flow.personalization.context import Context, at_cursor
from whispr_flow.personalization.learning import LearnedWords, correction, teach_request
from whispr_flow.personalization.projects import index_project, project_for
from whispr_flow.personalization.service import Personalization, vocabulary
from whispr_flow.personalization.snippets import BUILTINS, mask, render


@pytest.fixture
def settings(tmp_path):
    return Settings(
        dictionary_path=tmp_path / "manual.yml",
        learned_path=tmp_path / "learned.yml",
        snippets_path=tmp_path / "snippets.yml",
        project_roots=(tmp_path,),
    )


def test_two_consistent_edits_save_only_spelling(settings):
    store = LearnedWords(settings.learned_path)
    assert not store.observe("Dinner with Micheal.", "Dinner with Michael.")
    assert not settings.learned_path.exists()
    assert store.observe("Call Micheal.", "Call Michael.")
    assert settings.learned_path.stat().st_mode & 0o777 == 0o600
    assert "Dinner" not in settings.learned_path.read_text()
    assert LearnedWords(settings.learned_path).words() == {"micheal": "Michael"}
    assert vocabulary(settings).correct("Micheal!") == "Michael!"
    assert store.save("Micheal", None)
    assert not store.words()


def test_conflicting_edits_reset_confirmation_and_manual_wins(settings):
    store = LearnedWords(settings.learned_path)
    for replacement in ("Michael", "Michaela", "Michael"):
        assert not store.observe("Micheal", replacement)
    assert not store.words()
    store.save("micheal", "Michaela")
    assert not store.observe("Micheal", "Michael")
    assert store.words() == {"micheal": "Michaela"}
    settings.dictionary_path.write_text("replacements:\n  Micheal: Michael\n")
    assert vocabulary(settings).correct("Micheal") == "Michael"


@pytest.mark.parametrize(
    "old,new",
    [
        ("hello", "Hello"),
        ("Hello", "Hello Michael"),
        ("call mike", "cancel dinner"),
        ("23", "24"),
        ("fifteen", "fifty"),
        ("Micheal@example.com", "Michael@example.com"),
        ("https://Micheal", "https://Michael"),
        ("hello cat one", "hello bat one"),
        ("Micheal will call Sara", "Michael will call Sarah"),
        ("", "New words."),
    ],
)
def test_learning_rejects_non_spelling_edits(old, new):
    assert correction(old, new) is None


def test_teach_local_only(settings):
    store = LearnedWords(settings.learned_path)
    with pytest.raises(ValueError):
        store.save("my email", "name@example.com")
    assert teach_request("Remember the spelling super base as Supabase.") == (
        "super base",
        "Supabase",
    )
    assert teach_request("Remember this spelling for super base!") == ("super base", "")
    assert teach_request("Please remember that.") is None
    store.save("super base", "Supabase")
    assert vocabulary(settings).correct("Try super base.") == "Try Supabase."


def test_project_isolation_and_collisions(tmp_path):
    root = tmp_path / "test-repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "authService.ts").write_text(
        "function getUserById() {}\nconst userID = 0\nconst userId = 1"
    )
    (root / "pyproject.toml").write_text('[project]\ndependencies=["faster-whisper>=1.0"]')
    (root / "secrets.py").write_text("class HiddenKey: pass")
    (root / ".hidden.py").write_text("class HiddenFile: pass")
    (root / "vendor").mkdir()
    (root / "vendor" / "other.py").write_text("class VendorName: pass")
    outside = tmp_path / "outside.py"
    outside.write_text("class OutsideName: pass")
    (root / "linked.py").symlink_to(outside)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "untracked.py").write_text("class UntrackedName: pass")
    assert project_for(Window("1", "Test Repo - Code"), (tmp_path,)) == root
    assert project_for(Window("1", "Test Repo - Mail"), (tmp_path,)) is None
    assert project_for(Window("1", "Other - Code"), (tmp_path,)) is None
    project = index_project(root)
    assert (
        Context(project=project).correct("get user by id in auth service dot T S.")
        == "getUserById in authService.ts."
    )
    assert project["faster whisper"] == "faster-whisper"
    for k in (
        "hidden key",
        "hidden file",
        "vendor name",
        "outside name",
        "untracked name",
        "user id",
    ):
        assert k not in project


def test_context_spelling_scoped_and_unambiguous():
    ctx = Context(nearby="Message to Mikayla.")
    assert ctx.correct("Talk to Mikaila.") == "Talk to Mikayla."
    assert Context(nearby="Mikayla Mikaila").correct("Mikaila") == "Mikaila"
    assert Context().correct("Talk to Mikaila.") == "Talk to Mikaila."
    assert Context(nearby="Mikayla", words={"mikaila": "Mikaila"}).correct("Mikaila") == "Mikaila"


def test_manual_terms_and_boundaries():
    ctx = Context(words={"c++": "C++", "a b": "AB", "a b c": "ABC", "micheal": "Michael"})
    assert ctx.correct("Use c++ and a b c.") == "Use C++ and ABC."
    assert (
        ctx.correct("micheal@domain.com /micheal Micheals")
        == "micheal@domain.com /micheal Micheals"
    )


@pytest.mark.parametrize(
    "text,before,after,expected",
    [
        ("We met.", "Then", "again", " we met "),
        ("We met.", "Hi. ", "", "We met."),
        ("Michael.", "See ", ", please", "Michael"),
        ("I agree.", "And", "", " I agree."),
        ("Hello", "(", "world", "Hello "),
        ("\n", "", "", "\n"),
    ],
)
def test_join_at_caret(text, before, after, expected):
    assert at_cursor(text, before, after) == expected


def test_date_and_variables():
    stamp = datetime(2026, 12, 31, 16, 5)
    assert render(
        "{{date}} {{weekday}} {{iso_date}} {{time}} {{tomorrow}} {{year}}", {}, now=stamp
    ) == ("December 31, 2026 Thursday 2026-12-31 4:05 PM January 1, 2027 2026")
    assert mask("Today\u2019s date.", BUILTINS)[1] == {"WFSLOT1": "{{date}}"}
    assert mask("What is today's date?", BUILTINS)[1] == {}
    assert mask("Clipboard.", BUILTINS)[1] == {}
    with pytest.raises(ValueError):
        render("{{HOME}}", {})


def test_private_snippet_values_deferred_and_literal(settings):
    processor = TextProcessor(ollama_model="test")
    settings.snippets_path.write_text(
        'variables:\n  email: user@example.com\nsnippets:\n  my email: "{{email}}"\n'
    )
    context = vocabulary(settings)
    with (
        patch.object(processor, "_chat", return_value="The model lost the placeholder.") as chat,
        patch(
            "whispr_flow.personalization.snippets.clipboard", return_value="Press enter. {{email}}"
        ) as clip,
    ):
        standalone = processor.process("My email.", window_name="", context=context)
        chat.assert_not_called()
        assert standalone.expanded(context.variables) == "user@example.com"
        inline = processor.process(
            "Send to insert my email with insert clipboard and insert clipboard.",
            window_name="",
            context=context,
        )
        assert "user@example.com" not in str(chat.call_args)
        clip.assert_not_called()
        assert (
            inline.expanded(context.variables)
            == "Send to user@example.com with Press enter. {{email}} and Press enter. {{email}}."
        )
        clip.assert_called_once()
        assert not inline.press_enter


def test_private_window_and_hands_free_skip_reading(settings):
    service = Personalization(settings)
    try:
        with patch("whispr_flow.personalization.service.Field") as reader:
            job = service.begin(Window("1", "Password manager - Code", pid=7))
            assert not job.project and not job.hints().nearby
            service.begin(Window("1", "Editor", pid=7), hands_free=True)
            reader.assert_not_called()
    finally:
        service.close()


def test_field_reader_released_after_no_speech(settings):
    service = Personalization(settings)
    reader = MagicMock()
    try:
        with patch("whispr_flow.personalization.service.Field", return_value=reader):
            job = service.begin(Window("1", "Editor", pid=7))
            job.reader.result(timeout=2)
            service.finish()
            assert service.active is None
    finally:
        service.close()
        service._background.shutdown(wait=True)
    reader.close.assert_called_once()
    reader.watch.assert_not_called()
