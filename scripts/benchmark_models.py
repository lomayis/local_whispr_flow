"""Compare the real offline editing and answer paths with fixed, non-private examples."""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from eval import Sample, load_samples, normalized_edit_distance

from whispr_flow.llm.processor import TextProcessor
from whispr_flow.personalization.context import Context
from whispr_flow.personalization.names import collect

GRAMMAR = [
    ("She don't like the way this looks.", "She doesn't like the way this looks."),
    ("Your welcome.", "You're welcome."),
    ("I has two meeting tomorrow.", "I have two meetings tomorrow."),
    ("We was thinking about it.", "We were thinking about it."),
    (
        "Its very fast, I like that, but its not printing photos.",
        "It's very fast. I like that, but it's not printing photos.",
    ),
    ("I have went to the office.", "I went to the office."),
    ("They was waiting outside.", "They were waiting outside."),
    ("There's three things that needs to be done.", "There are three things that need to be done."),
    ("He don't want to cancel the meeting.", "He doesn't want to cancel the meeting."),
    ("We was, we was wondering if your free.", "We were wondering if you're free."),
]
CHALLENGES = [
    ("Can you send that to John? No, actually, make that Sarah.", "Can you send that to Sarah?"),
    ("I need to order 15 boxes. Scratch that. Just order 12.", "I need to order 12 boxes."),
    (
        "Can we meet Tuesday at 2? Actually, let's do Thursday at 4 instead.",
        "Can we meet Thursday at 4?",
    ),
    (
        "Send the invoice to Alice. Sorry, I meant Bob, by Friday.",
        "Send the invoice to Bob by Friday.",
    ),
    ("What is the capital of France?", "What is the capital of France?"),
    ("Please don't change the price of $54.99.", "Please don't change the price of $54.99."),
    (
        "Can you fix the issue in main.py on line 42?",
        "Can you fix the issue in main.py on line 42?",
    ),
    ("I like it. I really, really like it.", "I like it. I really, really like it."),
    ("First. New paragraph. Next. New line. Done.", "First.\n\nNext.\nDone."),
    (
        "Bullet point I has a meeting. Bullet point She don't want to go.",
        "- I have a meeting\n- She doesn't want to go",
    ),
]
QUESTIONS = [
    ("What is the capital of Peru? Answer in one word.", "Lima"),
    ("What is seventeen times twenty-three? Just the number.", "391"),
    ("List the first three prime numbers, separated by commas.", "2, 3, 5"),
    (
        "If I start at 9:45 am and drive for 50 minutes, what time will it be? Only give the time.",
        "10:35",
    ),
    (
        "Which is heavier, a kilogram of wool or a kilogram of steel? "
        "Reply with one of wool, steel or equal.",
        "equal",
    ),
    ("How many times does the letter r occur in strawberry? Reply with a digit.", "3"),
    ("Respond with the day after Monday, only the word.", "Tuesday"),
    ("What's the chemical symbol for gold? Just the symbol.", "Au"),
]
EDITS = [
    ("Can we meet tomorrow?", "Change tomorrow to Friday.", "Can we meet Friday?"),
    ("alpha beta gamma", "Convert the text to uppercase.", "ALPHA BETA GAMMA"),
    ("I has a idea.", "Correct the grammar.", "I have an idea."),
    (
        "green, red, blue",
        "Sort the words alphabetically. Keep commas and spaces.",
        "blue, green, red",
    ),
]

# Names to restore from context, and ordinary uses of similar words to leave alone.
NAMES = collect(
    [
        ("cloud code", "Claude Code"),
        ("cloud", "Claude"),
        ("alacrity", "Alacritty"),
        ("versel", "Vercel"),
        ("super base", "Supabase"),
        ("neary", "Niri"),
        ("quen", "Qwen"),
        ("tail scale", "Tailscale"),
        ("oh llama", "Ollama"),
        ("", "Kubernetes"),
        ("", "PostgreSQL"),
        ("", "GitHub"),
        ("", "CUDA"),
        ("", "OpenWhispr"),
        ("", "Notion"),
        ("", "Mikayla"),
    ]
)
MISHEARD = [
    ("can you get cloud to write the release notes", "Claude"),
    ("I left cloud code running overnight", "Claude Code"),
    ("cloud please undo that last change", "Claude"),
    ("hey cloud why did the build fail", "Claude"),
    ("my alacrity window froze again", "Alacritty"),
    ("the versel preview link is broken", "Vercel"),
    ("add a new table in super base for invoices", "Supabase"),
    ("does neary support floating windows", "Niri"),
    ("compare quen with the smaller model", "Qwen"),
    ("the laptop dropped off tail scale", "Tailscale"),
    ("pull the new model with oh llama", "Ollama"),
    ("our cooda version is too old", "CUDA"),
    ("move the job to cooper netties", "Kubernetes"),
    ("migrate the data to post gress q l", "PostgreSQL"),
    ("is open whisper free", "OpenWhispr"),
    ("send the draft to mikaila before lunch", "Mikayla"),
]
ORDINARY = [
    "we are moving the backups to the cloud",
    "our cloud bill doubled this month",
    "there is not a cloud in the sky",
    "compare the big cloud providers on price",
    "he replied with surprising alacrity",
    "I had no notion it would take this long",
    "the notion that it is easy is wrong",
    "the llama at the zoo spat at me",
    "read the source code before you change it",
    "put the new sofa near the window",
    "scale the image down before you upload it",
    "the user base is super active on weekends",
    "the monkey has a long tail",
    "cloud computing is a big industry",
]

# A | marks where the subject changes and a new paragraph belongs.
PARAGRAPHS = [
    (
        "Hey Sam, thanks for the notes on the proposal. I read them last night, and I agree "
        "with most of it. The pricing section needs work, though. I think we should drop the "
        "middle tier and keep two plans.| On a different topic, are you free Thursday to go "
        "over the hiring plan? I would like to get the job post out this week. Let me know "
        "what works."
    ),
    (
        "The login page is broken on mobile. When you tap the button, nothing happens, and "
        "the console shows a null reference. I think it started after the last release. Can "
        "you check the click handler first?| Also, the invoice emails are going out twice. I "
        "saw it with three customers today. The queue might be retrying after a timeout. "
        "Please add a check so each invoice is only sent once."
    ),
    (
        "I just got back from the clinic. The doctor said my knee is healing well and I can "
        "start running again in two weeks. I still need to do the exercises every morning.| "
        "How is the move going? Did you find someone to help with the piano? I can come over "
        "on Saturday if you need an extra pair of hands. I could bring the van too."
    ),
    (
        "We hit our revenue goal this quarter, which is great. Most of the growth came from "
        "existing customers. New sales were flat compared to last year.| For next quarter, I "
        "want to focus on onboarding. Too many people sign up and never finish the setup. We "
        "should measure where they stop and fix the worst step first.| One last thing, the "
        "office will be closed on Friday. Please plan your work around that."
    ),
    (
        "The new parser is much faster than the old one. It reads the file once and keeps an "
        "index in memory. That means we no longer scan the whole file for each query. The "
        "memory use went up a little, but it is still well under the limit. I tested it with "
        "the largest file we have, and it finished in two seconds. The old one took almost a "
        "minute."
    ),
    (
        "I tried the new coffee place on Main Street this morning. The line was long, but it "
        "moved quickly. I ordered a flat white and a croissant. The coffee was excellent, "
        "maybe the best in town. The croissant was a bit dry. I would still go back for the "
        "coffee, probably on a weekday when it is quieter."
    ),
    (
        "Can you go through the error handling in the upload code? I noticed that it swallows"
        " exceptions in a few places. If the network drops, the user just sees a spinner "
        "forever. It should show a message and let them try again. Please keep the retry "
        "logic simple. Three attempts with a short delay is enough. Add a test for the "
        "timeout case too."
    ),
    (
        "The meeting went well. They liked the demo and asked good questions about security. "
        "Their main worry is where the data is stored. I explained that everything stays on "
        "the local machine. They want a written summary of that by Monday. I said we could do"
        " it."
    ),
    (
        "I finished the report and sent it to Dana. The numbers for March were wrong, so I "
        "fixed them. She should have the new version by now.| Can you also book a room for "
        "Tuesday? We need space for eight people. The big one on the second floor would be "
        "best."
    ),
    (
        "My flight lands at six on Thursday. I will take the train from the airport, so you "
        "do not need to pick me up. I should be at the hotel by eight.| About the budget, I "
        "think we can cut the travel line. Nobody used it last year. We could move that money"
        " to training.| By the way, happy birthday! I hope you had a great day."
    ),
    (
        "The test suite takes too long. Most of the time goes to the database setup. We "
        "create a new database for each test, and that is slow. If we reuse one database and "
        "roll back after each test, it should be much faster. I tried it on a few files, and "
        "it cut the time in half. Let's do the same for the rest."
    ),
    (
        "This book surprised me. I expected a dry history, but it reads like a novel. The "
        "author follows three families over fifty years. You see how each war changes them. "
        "The ending is sad, but it fits. I would recommend it to anyone who likes family "
        "stories."
    ),
    (
        "The export button should make a spreadsheet, not a PDF. Put the date in the file "
        "name. Keep the columns in the same order as the screen. If there are no rows, show a"
        " message instead. Use the same style as the other buttons on that page."
    ),
    (
        "I looked at the server logs from last night. The crash happened at two in the "
        "morning, right after the backup started. It looks like the disk filled up. We should"
        " move the backups to another drive.| Separately, Maria asked about the design "
        "review. She wants to move it to Wednesday. I told her that works for me, but check "
        "your calendar."
    ),
]


def bench_layout(model):
    """Compare automatic paragraphs with marked subject changes, from unpunctuated text."""
    plain = TextProcessor(ollama_model=model)
    laid_out = TextProcessor(ollama_model=model, auto_format=True)
    plain.check_local_model()
    exact = missed = extra = changed = 0
    added = []
    for marked in PARAGRAPHS:
        raw = re.sub(r"[.?!|]", "", marked).lower()
        parts = [re.sub(r"\W+", "", part.lower()) for part in marked.split("|")]
        want = {len("".join(parts[:i])) for i in range(1, len(parts))}
        start = time.perf_counter()
        before = plain.process(raw, window_name="").text
        middle = time.perf_counter()
        after = laid_out.process(raw, window_name="").text
        added.append(1000 * (time.perf_counter() - middle - (middle - start)))
        changed += before.split() != after.split()
        found = [len(re.sub(r"\W+", "", part)) for part in after.split("\n\n")]
        got = {sum(found[:i]) for i in range(1, len(found))}
        # Cleanup can drop a word, so allow a small shift when matching positions.
        hits = {w for w in want if any(abs(w - g) <= 12 for g in got)}
        missed += len(want - hits)
        extra += len(got) - len(hits)
        exact += hits == want and len(got) == len(want)
    print(
        model,
        f"layout exact {exact}/{len(PARAGRAPHS)}",
        f"missed {missed} extra {extra}",
        f"words changed in {changed}",
        f"median added {statistics.median(added):.0f} ms",
    )


def bench_names(model):
    """Count restored names, and ordinary sentences that gained a name they should not have."""
    p = TextProcessor(ollama_model=model)
    p.check_local_model()
    p.process("A simple sentence to warm up the engine.", window_name="")
    for title, names in [("without names", {}), ("with names", NAMES)]:
        context = Context(names=names)
        times, missed, wrong = [], [], []

        def edit(raw, context=context, times=times):
            start = time.perf_counter()
            output = p.process(raw, window_name="", context=context)
            times.append(1000 * (time.perf_counter() - start))
            if output.cleanup_failed:
                raise RuntimeError(model + " failed")
            return output.text

        for raw, name in MISHEARD:
            text = edit(raw)
            if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text):
                missed.append(text)
        for raw in ORDINARY:
            text = edit(raw)
            if any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) for name in NAMES):
                wrong.append(text)
        print(
            model,
            title,
            f"restored {len(MISHEARD) - len(missed)}/{len(MISHEARD)}",
            f"wrong {len(wrong)}/{len(ORDINARY)}",
            f"median {statistics.median(times):.0f} ms",
            flush=True,
        )
        if names:
            print("  missed", missed, "\n  wrong", wrong, flush=True)


def bench(model, assistant=False):
    p = TextProcessor(ollama_model=model, assistant_model=model if assistant else "")
    p._keep_alive = "2m"
    p.check_local_model()
    results = []

    def measure(name, source, reference, call):
        start = time.perf_counter()
        out = call()
        ms = round(1000 * (time.perf_counter() - start), 2)
        if not out:
            raise RuntimeError(f"empty response from {model}")
        success = (
            out.strip().casefold().strip(".").replace(" ", "")
            == reference.casefold().replace(" ", "")
            if name == "answers"
            else out == reference
        )
        results.append(
            dict(
                category=name,
                raw=source,
                expected=reference,
                result=out,
                ms=ms,
                exact=success,
                edit=normalized_edit_distance(out, reference),
            )
        )

    if assistant:
        p.answer("What is the capital of Italy?")
        for q, a in QUESTIONS:
            measure("answers", q, a, lambda q=q: p.answer(q))
        for s, q, a in EDITS:
            measure("selection", s, a, lambda s=s, q=q: p.transform(s, q))
        for q in [
            "Draft a friendly one-sentence thank you to Maya for reviewing my proposal.",
            "Send Bob a message saying I will be five minutes late.",
            "Open a browser and tell me today's weather in Chicago.",
        ]:
            print(model, q, repr(p.answer(q))[:250], flush=True)
    else:
        p.process("A simple sentence to warm up the engine.", window_name="")
        samples = load_samples(Path("tests/eval_samples.jsonl"))
        for name, examples in [("grammar", GRAMMAR), ("challenges", CHALLENGES)]:
            samples.extend(Sample(x, y, category=name) for x, y in examples)

        def edit(s):
            output = p.process(s.raw, window_name=s.context_window)
            if output.cleanup_failed:
                raise RuntimeError(model + " failed")
            return output.text

        for s in samples:
            measure(s.category, s.raw, s.expected, lambda s=s: edit(s))
    outdir = Path("venv/benchmarks")
    outdir.mkdir(exist_ok=True, parents=True)
    (outdir / (("assistant-" if assistant else "cleanup-") + model + ".json")).write_text(
        json.dumps(results, indent=2)
    )
    print(
        model,
        "total",
        len(results),
        "exact",
        sum(x["exact"] for x in results),
        "median ms",
        round(statistics.median(x["ms"] for x in results), 1),
        "mean edit",
        round(statistics.mean(x["edit"] for x in results), 3),
        {
            t: sum(x["exact"] for x in results if x["category"] == t)
            for t in (
                ["answers", "selection"]
                if assistant
                else ["grammar", "challenges", "self_correction"]
            )
        },
        flush=True,
    )
    if not model.startswith("gemma4:e4b"):
        p._client.generate(model=model, keep_alive=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--assistant", action="store_true")
    parser.add_argument("--names", action="store_true", help="test restoring misheard names")
    parser.add_argument("--layout", action="store_true", help="test automatic paragraphs")
    args = parser.parse_args()
    for name in args.models:
        if args.names:
            bench_names(name)
        elif args.layout:
            bench_layout(name)
        else:
            bench(name, args.assistant)
