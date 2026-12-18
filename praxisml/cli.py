"""Command line for users and for agents with a shell. Every command prints JSON."""
import argparse
import json
import logging
import sys

from . import agent, learner, store
from .store import Language


def _read_lessons(path: str) -> list:
    """JSON Lines, one {"prompt": ..., "response": ...} per line; "-" is stdin."""
    stream = sys.stdin if path == "-" else open(path, encoding="utf-8")
    with stream:
        try:
            return [json.loads(line) for line in stream if line.strip()]
        except json.JSONDecodeError:
            raise ValueError("lessons file must be JSON Lines") from None


def _teach(args):
    if args.file:
        lessons = _read_lessons(args.file)
    elif len(args.pair) == 2:
        lessons = [{"prompt": args.pair[0], "response": args.pair[1]}]
    else:
        raise ValueError("give PROMPT and RESPONSE, or --file")
    return {"taught": Language(args.lang).require().teach(lessons, args.source)}


def _pending(args):
    if args.wrong is not None:
        agent.mark_wrong(*args.wrong)
        return {"queued": True}
    if args.discard is not None:
        prompt, code = args.discard
        return {"discarded": store.discard_pending(prompt, Language(code).code)}
    if args.propose is not None:
        stream = sys.stdin if args.propose == "-" else open(args.propose, encoding="utf-8")
        with stream:
            return {"proposed": store.propose_pending(json.load(stream), args.source)}
    return store.pending()


def _serve(args):
    from .server import serve
    serve(args.host, args.port, learning=not args.no_learning)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="praxisml", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser(
        "import", help="give a language its starting weights and curriculum from a PhysisML checkout")
    command.add_argument("physisml", help="path of the PhysisML repository")
    command.add_argument("--lang", required=True)
    command.add_argument("--checkpoint",
                         help="weights to import (default: final_dreamed.pt of the highest level)")
    command.set_defaults(run=lambda args: store.import_physisml(
        args.physisml, args.lang, args.checkpoint))

    command = commands.add_parser("ask", help="ask the model something")
    command.add_argument("prompt")
    command.add_argument("--lang", help="language to ask in (default: PRAXISML_LANGUAGE, "
                                        "or the only one imported)")
    command.set_defaults(run=lambda args: agent.ask(args.prompt, args.lang))

    command = commands.add_parser("teach", help="add or correct lessons")
    command.add_argument("pair", nargs="*", metavar="PROMPT RESPONSE")
    command.add_argument("--lang", required=True, help="language of the lessons (after PROMPT RESPONSE)")
    command.add_argument("--file", help='JSON Lines file, or "-" for stdin')
    command.add_argument("--source", default="user", help="who is teaching")
    command.set_defaults(run=_teach)

    command = commands.add_parser(
        "retract", help="remove every answer one source taught, giving back what it replaced")
    command.add_argument("--lang", required=True)
    command.add_argument("--source", required=True)
    command.set_defaults(run=lambda args: {"retracted": Language(args.lang).require().retract(
        args.source)})

    command = commands.add_parser("learn", help="consolidate the lessons of a language into its weights")
    command.add_argument("--lang", required=True)
    command.add_argument("--max-rounds", type=int, default=learner.DEFAULT_MAX_ROUNDS,
                         help="upper bound; learning stops earlier when it stops paying")
    command.set_defaults(run=lambda args: learner.consolidate(
        Language(args.lang).require(), args.max_rounds))

    command = commands.add_parser("list", help="languages and their last consolidation report")
    command.set_defaults(run=lambda args: [language.info() for language in store.languages()])

    command = commands.add_parser("pending", help="requests waiting for a teacher")
    command.add_argument("--discard", nargs=2, metavar=("PROMPT", "LANG"),
                         help="drop a request without teaching it")
    command.add_argument("--wrong", nargs=3, metavar=("PROMPT", "LANG", "ANSWER"),
                         help="queue a request whose answer was wrong, to be taught again")
    command.add_argument("--propose", metavar="FILE",
                         help='JSON list of {"prompt", "language", "response"} to propose '
                              "for a person to confirm; - is stdin")
    command.add_argument("--source", default="cli", help="who proposes, with --propose")
    command.set_defaults(run=_pending)

    command = commands.add_parser("serve", help="HTTP API, MCP endpoint and chat endpoint")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", type=int, default=8766)
    command.add_argument("--no-learning", action="store_true",
                         help="only answer and collect lessons: weights are learned elsewhere")
    command.set_defaults(run=_serve)

    args = parser.parse_args(argv)
    # Progress goes to stderr, one line per learning round; stdout stays JSON.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = args.run(args)
    except (ValueError, LookupError, OSError) as error:
        message = error.strerror if isinstance(error, OSError) else str(error)
        print(json.dumps({"error": message}))
        return 2
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
