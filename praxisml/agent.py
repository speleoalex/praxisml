"""Answer a request with the weights in use, or admit that nobody taught it."""
import os

from .model import GPT
from .store import Language, add_pending, languages, normalize

# Weights file -> (its mtime, model): newly adopted weights are picked up
# without restarting the process.
_models: dict[str, tuple[int, GPT]] = {}

# Below this confidence an answer is a guess: the model says it does not know
# and the request waits for a teacher. Confidence is the lowest probability
# among the chosen tokens. Measured on the imported weights (600 curriculum
# requests per language, 200 in the other language, 70 unseen nouns, 20 free
# requests): it turns away 0.6% of right Italian answers and 1.3% of English
# ones, and catches most answers given in the wrong language (95 of 102 in
# Italian, 63 of 114 in English), 19 of 28 free requests answered with
# nonsense, and a lesson learned with a misspelling. At 0.6 the right answers
# lost would be 2-3%.
MIN_CONFIDENCE = 0.5


def _model(language: Language) -> GPT:
    path = language.current_model_path()
    modified = path.stat().st_mtime_ns
    cached = _models.get(language.code)
    if cached is None or cached[0] != modified:
        cached = _models[language.code] = (modified, GPT.load(path))
    return cached[1]


def default_language() -> Language:
    """PRAXISML_LANGUAGE, or the only language imported. With several and no
    default the caller must choose: a model asked in another language answers
    with confident nonsense, so guessing is worse than asking."""
    code = os.environ.get("PRAXISML_LANGUAGE")
    if code:
        return Language(code).require()
    imported = languages()
    if not imported:
        raise LookupError("no language imported yet")
    if len(imported) > 1:
        raise ValueError("several languages are imported: say which one, or set PRAXISML_LANGUAGE")
    return imported[0]


def ask(prompt: str, language_code: str | None = None) -> dict:
    """The model's answer. An admission of ignorance, a question back or a
    guess below MIN_CONFIDENCE is queued for a teacher: that is how the model
    asks to be taught. A guess is replaced by the language's admission and
    returned apart, as 'guess'."""
    if not isinstance(prompt, str) or not normalize(prompt):
        raise ValueError("prompt must be a non-empty string")
    language = Language(language_code).require() if language_code is not None \
        else default_language()
    prompt = normalize(prompt)
    answer, confidence = _model(language).answer(language.tokenizer(), prompt)
    known = not language.is_unknown(answer)
    result = {"known": known, "language": language.code, "answer": answer,
              "confidence": round(confidence, 4)}
    if known and confidence < MIN_CONFIDENCE:
        result.update(known=False, answer=language.profile()["admission"], guess=answer)
    if not result["known"]:
        add_pending(prompt, language.code, answer)
    return result


def mark_wrong(prompt: str, language_code: str, answer: str) -> None:
    """Queue a request whose answer a person found wrong: a wrong answer never
    reaches the queue by itself, since the model does not doubt it."""
    if not isinstance(prompt, str) or not isinstance(answer, str) or not normalize(prompt):
        raise ValueError("prompt and answer must be strings")
    language = Language(language_code).require()
    add_pending(normalize(prompt), language.code, answer.strip(), wrong=True)
