"""Compare the real offline editing and answer paths with fixed, non-private examples."""

import argparse
import json
import statistics
import time
from pathlib import Path

from eval import Sample, load_samples, normalized_edit_distance

from whispr_flow.llm.processor import TextProcessor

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
    args = parser.parse_args()
    for name in args.models:
        bench(name, args.assistant)
