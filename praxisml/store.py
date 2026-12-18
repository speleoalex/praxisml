"""What the model was born with, what it was taught since, and what nobody
has taught it yet. One folder per language, as in PhysisML: each language has
its own weights, vocabulary, curriculum and lessons.
"""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import unicodedata
from pathlib import Path

from .model import ENDS_SENTENCE, MAX_ANSWER_TOKENS, GPT
from .tokenizer import EOS, Tokenizer

LANGUAGE_PATTERN = re.compile(r"[a-z]{2}")
MAX_PROMPT_TOKENS = 80
# The curriculum is written without apostrophes: "l ape", "cos è", "don t".
_APOSTROPHES = str.maketrans({"'": " ", "’": " ", "`": " "})

# One process may serve several teachers at once; every read-modify-write of a
# data file goes through this lock.
_write_lock = threading.Lock()


def home() -> Path:
    return Path(os.environ.get("PRAXISML_HOME") or Path.home() / ".praxisml")


def normalize(text: str) -> str:
    """The form the curriculum is written in: lower case, no apostrophes, single
    spaces. A request written any other way would be made of tokens the model
    has never seen together."""
    text = unicodedata.normalize("NFC", text).lower().translate(_APOSTROPHES)
    return " ".join(text.replace(EOS.lower(), " ").split())


def _read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def _read_pairs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def lessons_hash(lessons: dict[str, dict]) -> str:
    """Fingerprint of what the model is asked to learn: requests and answers,
    not who taught them."""
    taught = sorted((prompt, row["response"]) for prompt, row in lessons.items())
    return hashlib.sha256(json.dumps(taught, ensure_ascii=False).encode()).hexdigest()[:16]


class Language:
    """The model of one language and everything it learns from."""

    def __init__(self, code: str):
        # The code becomes a directory: the pattern is what keeps it inside home().
        if not isinstance(code, str) or not LANGUAGE_PATTERN.fullmatch(code):
            raise ValueError("language must be a two-letter code such as it or en")
        self.code = code
        self.directory = home() / code
        self.base_path = self.directory / "base.pt"
        self.model_path = self.directory / "model.pt"
        self.retracted_path = self.directory / "retracted.jsonl"
        self._tokenizer: Tokenizer | None = None

    def require(self) -> "Language":
        if not self.base_path.exists():
            raise LookupError("unknown language: import its PhysisML weights first")
        return self

    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            self._tokenizer = Tokenizer(self.directory / "tokenizer.json")
        return self._tokenizer

    def profile(self) -> dict:
        """How this language admits ignorance and asks what a thing is."""
        return _read_json(self.directory / "language.json")

    def current_model_path(self) -> Path:
        """The weights in use: the last adopted ones, or the imported ones."""
        return self.model_path if self.model_path.exists() else self.base_path

    def is_unknown(self, answer: str) -> bool:
        """An admission of ignorance, or a question back: both were taught by
        PhysisML's curriculum as the honest reply to something never seen."""
        return not answer or answer.endswith("?") or bool(
            re.search(self.profile()["admission_pattern"], answer))

    def curriculum(self) -> list[tuple[str, str]]:
        """What the imported weights were trained on, replayed at every
        consolidation so that new lessons do not erase it."""
        return [(row["prompt"], row["response"])
                for row in _read_pairs(self.directory / "curriculum.jsonl")]

    def unseen(self, kind: str) -> list[str]:
        """Requests about nouns that neither the curriculum nor a lesson ever
        mentioned: the honest answer to each is not to know. The "probe" ones
        measure whether learning new nouns taught the model to invent the
        rest; the "rehearsal" ones, different nouns, are replayed so that it
        does not."""
        taught = {word for prompt, row in self.lessons().items()
                  for word in re.findall(r"\w+", prompt + " " + row["response"])}
        return [prompt for prompt in _read_json(self.directory / "unseen.json", {}).get(kind, [])
                if re.findall(r"\w+", prompt)[-1] not in taught]

    def lessons(self) -> dict[str, dict]:
        """Normalized request -> {"response", "source"}, plus "replaced": the
        answers it replaced, oldest first, when there are any."""
        return _read_json(self.directory / "lessons.json", {})

    def check_pair(self, prompt, response) -> tuple[str, str]:
        """A request and its answer in the form the model can learn: normalized,
        short enough, and the answer one sentence, since the model stops
        talking at the first sentence it closes."""
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise ValueError('every lesson must be {"prompt": str, "response": str}')
        prompt, response = normalize(prompt), normalize(response)
        if not prompt or not response:
            raise ValueError("prompt and response must not be empty")
        if not response.endswith(ENDS_SENTENCE):
            response += "."
        if any(mark in response[:-1] for mark in ENDS_SENTENCE):
            raise ValueError("the response must be one sentence: no . ! ? before its end")
        tokenizer = self.tokenizer()
        if len(tokenizer.encode(prompt)) > MAX_PROMPT_TOKENS:
            raise ValueError("prompt too long")
        if len(tokenizer.encode(" " + response)) >= MAX_ANSWER_TOKENS:
            raise ValueError("response too long")
        return prompt, response

    def teach(self, pairs: list, source: str) -> int:
        """Add or correct lessons. Teaching a request again replaces its answer,
        and the replaced answer is kept under "replaced" for `retract`."""
        if not isinstance(source, str) or not source or not isinstance(pairs, list):
            raise ValueError("lessons must be a list and source a non-empty string")
        taught = {}
        for pair in pairs:
            if not isinstance(pair, dict):
                raise ValueError('every lesson must be {"prompt": str, "response": str}')
            prompt, response = self.check_pair(pair.get("prompt"), pair.get("response"))
            taught[prompt] = {"response": response, "source": source}
        with _write_lock:
            lessons = self.lessons()
            for prompt, row in taught.items():
                lessons[prompt] = _replace(lessons.get(prompt), row)
            _write_json(self.directory / "lessons.json", lessons)
            _write_json(_pending_path(), [
                row for row in pending()
                if row["prompt"] not in taught or row["language"] != self.code])
        return len(taught)

    def retract(self, source: str) -> int:
        """Remove every answer a source taught, as PhysisML retracts a batch:
        all of it, and reversibly. Where the source had replaced someone
        else's answer, that answer comes back; the removed ones are appended to
        retracted.jsonl. Returns how many answers were removed."""
        if not isinstance(source, str):
            raise ValueError("source must be a string")
        with _write_lock:
            kept, removed = {}, []
            for prompt, row in self.lessons().items():
                entries = [*row.get("replaced", []),
                           {"response": row["response"], "source": row["source"]}]
                left = [entry for entry in entries if entry["source"] != source]
                removed += [{"prompt": prompt, **entry} for entry in entries
                            if entry["source"] == source]
                if left:
                    kept[prompt] = {**left[-1], "replaced": left[:-1]} if left[:-1] else left[-1]
            if removed:
                retracted_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                with open(self.retracted_path, "a", encoding="utf-8") as ledger:
                    for row in removed:
                        ledger.write(json.dumps({**row, "retracted_at": retracted_at},
                                                ensure_ascii=False) + "\n")
                _write_json(self.directory / "lessons.json", kept)
        return len(removed)

    def retracted_since_learning(self) -> bool:
        """Whether the weights in use may still hold answers retracted after
        they were adopted. Learning on from them would replay only what is
        left, and a retracted answer would stay in the weights."""
        return self.retracted_path.exists() and self.model_path.exists() and \
            self.retracted_path.stat().st_mtime > self.model_path.stat().st_mtime

    def material(self) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """(lessons, replay): the lessons, and the curriculum without what the
        lessons contradict.

        One request carries one answer. A lesson replaces the curriculum's
        answer to the same request, under any praise or retry prefix. And a
        lesson that says what a noun is removes every place where the
        curriculum taught not to know that noun: PhysisML's retraction of an
        admission, all of a noun or none of it."""
        lessons = [(prompt, row["response"]) for prompt, row in self.lessons().items()]
        question = re.compile(self.profile()["question_pattern"])
        prompts = {prompt for prompt, _ in lessons}
        learned_nouns = {found.group(1) for prompt, response in lessons
                         if not self.is_unknown(response)
                         for found in [question.search(prompt)] if found}
        replay = []
        for prompt, response in self.curriculum():
            if prompt in prompts or any(prompt.endswith(" " + taught) for taught in prompts):
                continue
            if self.is_unknown(response) and learned_nouns & set(re.findall(r"\w+", prompt)):
                continue
            replay.append((prompt, response))
        return lessons, replay

    def needs_learning(self, quiet_seconds: float) -> bool:
        """Taught something since the last consolidation, adopted or rejected,
        and no lesson for quiet_seconds: a batch sent in several requests is
        learned once, and a rejected attempt is not retried on the same lessons."""
        path = self.directory / "lessons.json"
        if not path.exists() or time.time() - path.stat().st_mtime < quiet_seconds:
            return False
        if not self.lessons() and not self.retracted_since_learning():
            return False
        report = self.report() or {}
        tried = {report.get("lessons_hash"), (report.get("rejected") or {}).get("lessons_hash")}
        return lessons_hash(self.lessons()) not in tried

    def report(self) -> dict | None:
        return _read_json(self.directory / "report.json")

    def write_report(self, report: dict) -> None:
        _write_json(self.directory / "report.json", report)

    def info(self) -> dict:
        return {"language": self.code, "name": self.profile()["name"],
                "curriculum": len(self.curriculum()), "lessons": len(self.lessons()),
                "report": self.report()}


def _replace(old: dict | None, new: dict) -> dict:
    """The new answer for a request, keeping the ones it replaces in order."""
    if old is None or (old["response"], old["source"]) == (new["response"], new["source"]):
        return old or new
    replaced = [*old.get("replaced", []), {"response": old["response"], "source": old["source"]}]
    return {**new, "replaced": replaced}


def languages() -> list[Language]:
    if not home().is_dir():
        return []
    return [Language(path.name) for path in sorted(home().iterdir())
            if LANGUAGE_PATTERN.fullmatch(path.name) and (path / "base.pt").exists()]


def unlearned(quiet_seconds: float) -> list[Language]:
    """Every language with lessons to consolidate, see Language.needs_learning."""
    return [language for language in languages() if language.needs_learning(quiet_seconds)]


def _pending_path() -> Path:
    return home() / "pending.json"


def pending() -> list[dict]:
    """Requests the model could not answer, waiting for a teacher."""
    return _read_json(_pending_path(), [])


def add_pending(prompt: str, language: str, said: str, wrong: bool = False) -> None:
    """Queue a request with what the model said: its admission, its question
    back, or an answer a person marked as wrong. Asking again refreshes it."""
    row = {"prompt": prompt, "language": language, "said": said, "wrong": wrong}
    with _write_lock:
        rows = []
        for old in pending():
            if (old["prompt"], old["language"]) != (prompt, language):
                rows.append(old)
            else:
                row["wrong"] = wrong or old["wrong"]
                if "proposal" in old:
                    row["proposal"] = old["proposal"]
        _write_json(_pending_path(), rows + [row])


def propose_pending(proposals: list, source: str) -> int:
    """Attach an answer proposed by an agent to waiting requests, for a person
    to confirm or correct before anything is taught. Returns how many requests
    got one; a proposal for a request no longer waiting is ignored."""
    if not isinstance(source, str) or not source or not isinstance(proposals, list):
        raise ValueError("proposals must be a list and source a non-empty string")
    checked = {}
    for proposal in proposals:
        if not isinstance(proposal, dict):
            raise ValueError('every proposal must be {"prompt", "language", "response"}')
        language = Language(proposal.get("language")).require()
        prompt, response = language.check_pair(proposal.get("prompt"), proposal.get("response"))
        checked[prompt, language.code] = {"response": response, "source": source}
    with _write_lock:
        rows = pending()
        found = 0
        for row in rows:
            if (row["prompt"], row["language"]) in checked:
                row["proposal"] = checked[row["prompt"], row["language"]]
                found += 1
        _write_json(_pending_path(), rows)
    return found


def discard_pending(prompt: str, language: str) -> int:
    """Drop a request without teaching it, for one nobody should answer."""
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    with _write_lock:
        rows = pending()
        kept = [row for row in rows
                if (row["prompt"], row["language"]) != (normalize(prompt), language)]
        _write_json(_pending_path(), kept)
    return len(rows) - len(kept)


def import_physisml(repository: str, code: str, checkpoint: str | None = None) -> dict:
    """Give a language its starting point from a PhysisML checkout: the weights
    of the highest level built, their vocabulary, the gold pairs of every level
    as the curriculum to replay, and how the language admits ignorance.

    The imported weights are never changed: a retraction starts again from them.
    Languages listed in unseen.json also get the requests that measure honesty."""
    language = Language(code)
    if language.base_path.exists():
        raise ValueError("language already imported")
    root = Path(repository)
    material = root / "training_files" / code
    if not (material / "language.json").exists():
        raise ValueError("no such language in that PhysisML checkout")
    if checkpoint is None:
        levels = sorted((root / "models" / "checkpoints" / code).glob("level_*/final_dreamed.pt"),
                        key=lambda path: int(path.parent.name.split("_")[1]))
        if not levels:
            raise ValueError("that PhysisML checkout has no built weights for the language")
        checkpoint = levels[-1]
    checkpoint = Path(checkpoint)
    # PhysisML checkpoints hold tensors and a plain config: nothing else is unpickled.
    model = GPT.load(checkpoint)
    Tokenizer(checkpoint.parent / "tokenizer.json")

    pairs = {}
    for path in sorted(material.glob("*/qa_pairs.jsonl"), key=lambda path: int(path.parent.name)):
        for row in _read_pairs(path):
            # A later level's answer to the same request is the current one.
            pairs[row["prompt"]] = {"prompt": row["prompt"], "response": row["response"],
                                    "level": int(path.parent.name)}
    manifest = _read_json(material / "language.json")
    surface = manifest["surface"]

    known_words = {word for row in pairs.values()
                   for word in re.findall(r"\w+", row["prompt"] + " " + row["response"])}
    unseen = {kind: [prompt for prompt in prompts
                     if re.findall(r"\w+", prompt)[-1] not in known_words]
              for kind, prompts in _read_json(Path(__file__).parent / "unseen.json").get(code, {}).items()}

    language.directory.mkdir(parents=True)
    _write_json(language.directory / "unseen.json", unseen)
    shutil.copyfile(checkpoint.parent / "tokenizer.json", language.directory / "tokenizer.json")
    with open(language.directory / "curriculum.jsonl", "w", encoding="utf-8") as stream:
        for row in pairs.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_json(language.directory / "language.json", {
        "name": manifest["name"], "admission": surface["admission"],
        "admission_pattern": surface["admission_pattern"],
        "question_pattern": surface["question_pattern"]})
    model.save(language.base_path)
    return language.info()
