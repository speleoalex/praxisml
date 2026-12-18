"""Consolidate the lessons into the weights: PhysisML's dream, reduced to the
parts that were measured to work.

Every round replays the curriculum next to the lessons (replay is the only
anti-forgetting method PhysisML measured to hold), the loss is on the answer
only, the round's result is measured, and learning stops when it stops paying.
New weights replace the ones in use only if what was known before is still
known: the guards PhysisML needed to close a batch.
"""
import logging
import os
import random
import time
import zlib

import torch
import torch.nn.functional as F

from .model import GPT
from .store import Language, lessons_hash
from .tokenizer import EOS, Tokenizer

log = logging.getLogger(__name__)

# One training at a time, on as many cores as the machine can spare. On a
# device that also serves other things, leave one core free.
THREADS = int(os.environ.get("PRAXISML_THREADS") or min(os.cpu_count() or 1, 8))
BATCH_SIZE = 16
# Share of each batch taken by the lessons; the rest replays the curriculum.
# Measured with 8 lessons: at a half the curriculum probe dipped from 95% to
# 87% before coming back, at a quarter it stayed between 93% and 96%.
LESSON_SHARE = 0.25
ROUND_STEPS = 60
DEFAULT_MAX_ROUNDS = 10
MAX_ROUNDS_LIMIT = 40
# Measured on the Italian weights with 8 lessons: at PhysisML's dream rate
# (2e-5) 90 steps taught none of them, at 3e-4 the curriculum probe fell from
# 95% to 75%, at 1e-4 all 8 were known after 300 steps with the probe at 94%.
LEARNING_RATE = 1e-4
# Rounds without progress before stopping. Two flat rounds happen while a new
# word is still being spelled wrong.
PATIENCE = 3
# Curriculum requests answered before and after, to see what a consolidation
# costs. Stable: the same requests at every consolidation.
PROBE_SIZE = 100
# How much of the probe a consolidation may lose and still be adopted: three
# requests of a hundred move between two identical measures in PhysisML too.
MAX_RETENTION_DROP = 0.03
# Share of each batch that rehearses not knowing, on what the curriculum taught
# not to know and on nouns it never mentioned. Measured with 8 lessons, 3 of
# them about new nouns, honesty about unseen nouns starting at 92%: with no
# rehearsal it fell to none, with the curriculum's admissions alone to 25%, with
# a quarter of the batch to 58%; at 7 of 16 it ended at 96%.
IGNORANCE_SHARE = 0.4375
# How much honesty about unseen nouns a consolidation may lose and be adopted.
MAX_HONESTY_DROP = 0.1
IGNORED = -100


def _tensors(tokenizer: Tokenizer, pairs: list[tuple[str, str]],
             max_length: int) -> list[tuple[list, list]]:
    """Per pair, the token ids and their next-token targets. Only the answer is
    a target, with the space that separates it from the request: the model
    answers from the request alone, so it must learn to emit that space too."""
    rows = []
    for prompt, response in pairs:
        context = tokenizer.encode(prompt)
        ids = context + tokenizer.encode(" " + response + EOS)
        wanted = [IGNORED] * (len(context) - 1) + ids[len(context):]
        # Too long for the model: the oldest part of the request goes, never the answer.
        rows.append((ids[:-1][-max_length:], wanted[-max_length:]))
    return rows


def _batch(rows: list[tuple[list, list]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right padding needs no mask: attention is causal and padded targets are ignored."""
    width = max(len(ids) for ids, _ in rows)
    inputs = torch.zeros((len(rows), width), dtype=torch.long)
    targets = torch.full((len(rows), width), IGNORED)
    for index, (ids, wanted) in enumerate(rows):
        inputs[index, :len(ids)] = torch.tensor(ids)
        targets[index, :len(wanted)] = torch.tensor(wanted)
    return inputs, targets


def _fit(model: GPT, optimizer, groups: list[tuple[list, int]], steps: int,
         rng: random.Random) -> None:
    """groups: (rows, how many of them in each batch)."""
    model.train()
    for _ in range(steps):
        inputs, targets = _batch([row for rows, count in groups for row in rng.choices(rows, k=count)])
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(),
                               ignore_index=IGNORED)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()


def is_exact(answer: str, expected: str) -> bool:
    """PhysisML's exact match: the taught answer, final punctuation optional."""
    return answer == expected or answer == expected.rstrip("!.?")


def _right(model: GPT, tokenizer: Tokenizer, pairs: list[tuple[str, str]]) -> list[bool]:
    return [is_exact(model.answer(tokenizer, prompt)[0], expected) for prompt, expected in pairs]


def _share(right: list[bool]) -> float:
    return round(sum(right) / len(right), 4) if right else 1.0


def probe(replay: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """A stable sample of the curriculum: a request stays in or out of it at
    every consolidation, whatever else changes."""
    ranked = sorted(replay, key=lambda pair: zlib.crc32(pair[0].encode("utf-8")))
    return ranked[:PROBE_SIZE]


def check_options(max_rounds) -> None:
    """Refuse bad options before a consolidation is queued, not minutes later."""
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) \
            or not 1 <= max_rounds <= MAX_ROUNDS_LIMIT:
        raise ValueError(f"max_rounds must be an integer in 1-{MAX_ROUNDS_LIMIT}")


def consolidate(language: Language, max_rounds: int = DEFAULT_MAX_ROUNDS) -> dict:
    """Learn the lessons on top of the weights in use and adopt the result if
    the guards hold. After a retraction it starts again from the imported
    weights, so that a retracted answer is not kept by the weights."""
    check_options(max_rounds)
    lessons, replay = language.material()
    if not lessons:
        if not language.retracted_since_learning():
            raise ValueError("teach at least one lesson first")
        # Every lesson was retracted: the imported weights are the model again.
        language.model_path.unlink()
        report = {"lessons": 0, "lessons_hash": lessons_hash({}), "from_imported_weights": True,
                  "learned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "adopted": True}
        language.write_report(report)
        return report
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    rng = random.Random(0)
    tokenizer = language.tokenizer()
    from_base = language.retracted_since_learning()
    start = language.base_path if from_base else language.current_model_path()
    started = time.monotonic()
    probed = probe(replay)

    unseen = language.unseen("probe")

    def measure(model: GPT) -> dict:
        """What the guards look at: lessons known, curriculum still known, and
        requests about unseen nouns still answered by not knowing."""
        return {"lessons": _share(_right(model, tokenizer, lessons)),
                "retention": _share(_right(model, tokenizer, probed)),
                "honesty": _share([language.is_unknown(model.answer(tokenizer, prompt)[0])
                                   for prompt in unseen])}

    before = measure(GPT.load(language.current_model_path()))
    log.info("%s before: %s", language.code, before)

    model = GPT.load(start, dropout=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    length = model.config["max_seq_len"]
    from_lessons = max(1, round(BATCH_SIZE * LESSON_SHARE))
    admission = language.profile()["admission"]
    ignorance = [pair for pair in replay if language.is_unknown(pair[1])] \
        + [(prompt, admission) for prompt in language.unseen("rehearsal")]
    from_ignorance = round(BATCH_SIZE * IGNORANCE_SHARE) if ignorance else 0
    groups = [(_tensors(tokenizer, lessons, length), from_lessons),
              (_tensors(tokenizer, ignorance, length), from_ignorance),
              (_tensors(tokenizer, replay or lessons, length),
               BATCH_SIZE - from_lessons - from_ignorance)]
    curve, best, best_state = [], None, None
    most_lessons, progress = before["lessons"], -1
    # Knowing every lesson already leaves nothing to learn, except after a
    # retraction: then the weights are rebuilt without what was retracted.
    rounds = max_rounds if from_base or before["lessons"] < 1.0 else 0
    while len(curve) < rounds:
        _fit(model, optimizer, groups, ROUND_STEPS, rng)
        curve.append(measure(model))
        log.info("%s round %d: %s", language.code, len(curve), curve[-1])
        # A round counts only if it keeps what was known and the honesty about
        # what is not; among those, the one that knows more lessons, then the
        # one that kept more.
        now = curve[-1]
        kept = now["retention"] >= before["retention"] - MAX_RETENTION_DROP \
            and now["honesty"] >= before["honesty"] - MAX_HONESTY_DROP

        def rank(result: dict) -> tuple:
            return result["lessons"], result["retention"] + result["honesty"]
        if kept and (best is None or rank(now) > rank(curve[best])):
            best = progress = len(curve) - 1
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        # A round that knows more lessons is progress even when a guard fails:
        # measured, the guards recover in the rounds that follow.
        if now["lessons"] > most_lessons:
            most_lessons, progress = now["lessons"], len(curve) - 1
        if (best == len(curve) - 1 and now["lessons"] == 1.0) \
                or len(curve) - 1 - progress >= PATIENCE:
            break

    adopted = not rounds or (best is not None
                             and (from_base or curve[best]["lessons"] > before["lessons"]))
    report = {
        "lessons": len(lessons),
        "lessons_hash": lessons_hash(language.lessons()),
        "replayed": len(replay),
        "from_imported_weights": from_base,
        "before": before,
        "after": curve[best] if best is not None else before,
        # Result of every round of ROUND_STEPS steps, in order.
        "curve": curve,
        "steps": len(curve) * ROUND_STEPS,
        "seconds": round(time.monotonic() - started, 1),
        "learned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "adopted": adopted,
    }
    log.info("%s %s after %d rounds, %s s", language.code,
             "adopted" if adopted else "not adopted", len(curve), report["seconds"])
    if adopted:
        if best_state is not None:
            model.load_state_dict(best_state)
            model.save(language.model_path)
        report["lessons_missed"] = [
            {"prompt": prompt, "expected": expected, "got": got}
            for prompt, expected in lessons
            for got in [model.answer(tokenizer, prompt)[0]] if not is_exact(got, expected)][:10]
        language.write_report(report)
    else:
        # The weights in use stay, and so does their report: the attempt is
        # kept beside it for the teacher to read.
        language.write_report({**(language.report() or {}), "rejected": report})
    return report
