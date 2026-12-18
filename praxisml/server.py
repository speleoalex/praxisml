"""HTTP service: the same operations as the command line, three ways.

A plain JSON API, an MCP endpoint (`POST /mcp`, Streamable HTTP) for agents
that speak the Model Context Protocol, and an OpenAI-compatible chat endpoint
(`/v1/chat/completions`) for clients that want to talk to the model.
"""
import hmac
import ipaddress
import json
import os
import queue
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import agent, learner, store
from .store import Language

MAX_BODY_BYTES = 1_000_000
PAGE = Path(__file__).parent / "web" / "index.html"
# The page holds no data, so it is served without a token; everything it shows
# comes from the API. Inline script and style only, talking to this origin.
PAGE_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
               "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# A teacher quiet for this long has finished its batch: learn it.
QUIET_SECONDS = 60
SCAN_SECONDS = 30
MCP_PROTOCOL = "2025-03-26"

ACTIVE = ("queued", "running")
# language -> "queued", "running", or the message of its last failure.
_learning: dict[str, str] = {}
# language -> lessons_hash of a failed consolidation: the watcher does not
# retry it until the lessons change.
_failed: dict[str, str] = {}
_learning_lock = threading.Lock()
_queue: "queue.Queue[tuple[Language, int]]" = queue.Queue()
_worker: threading.Thread | None = None
# False on a machine that only answers and collects lessons.
_learning_enabled = True


def _enqueue(language: Language, max_rounds: int) -> bool:
    """False when that language is already queued or learning."""
    global _worker
    with _learning_lock:
        if _learning.get(language.code) in ACTIVE:
            return False
        _learning[language.code] = "queued"
        if _worker is None:
            _worker = threading.Thread(target=_work, daemon=True)
            _worker.start()
    _queue.put((language, max_rounds))
    return True


def _work() -> None:
    """The only thread that learns: two consolidations at once would share the
    CPU and each take twice as long."""
    while True:
        language, max_rounds = _queue.get()
        with _learning_lock:
            _learning[language.code] = "running"
        failure = "learning failed"
        try:
            learner.consolidate(language, max_rounds)
            failure = ""
        except ValueError as error:
            failure = str(error)
        except Exception:
            traceback.print_exc()
        with _learning_lock:
            if failure:
                _learning[language.code] = failure
                _failed[language.code] = store.lessons_hash(language.lessons())
            else:
                del _learning[language.code]


def _watch() -> None:
    """Consolidate every language taught since its last consolidation, whoever
    taught it: an agent over HTTP or a person with the command line."""
    while True:
        try:
            for language in store.unlearned(QUIET_SECONDS):
                if _failed.get(language.code) != store.lessons_hash(language.lessons()):
                    _enqueue(language, learner.DEFAULT_MAX_ROUNDS)
        except Exception:
            traceback.print_exc()
        time.sleep(SCAN_SECONDS)


def _info(language: Language) -> dict:
    with _learning_lock:
        state = _learning.get(language.code)
    return {**language.info(), "learning": state if state in ACTIVE else None,
            "learning_error": state if state not in ACTIVE else None}


def _route(method: str, parts: list[str], body: dict):
    match method, parts:
        case "GET", ["languages"]:
            return 200, [_info(language) for language in store.languages()]
        case "POST", ["ask"]:
            return 200, agent.ask(body.get("prompt"), body.get("language"))
        case "GET", ["languages", code, "lessons"]:
            return 200, Language(code).require().lessons()
        case "POST", ["languages", code, "lessons"]:
            taught = Language(code).require().teach(body.get("lessons"), body.get("source", "agent"))
            return 200, {"taught": taught}
        case "POST", ["languages", code, "retract"]:
            return 200, {"retracted": Language(code).require().retract(body.get("source"))}
        case "POST", ["languages", code, "learn"]:
            if not _learning_enabled:
                raise ValueError("learning is disabled on this server")
            language = Language(code).require()
            max_rounds = body.get("max_rounds", learner.DEFAULT_MAX_ROUNDS)
            learner.check_options(max_rounds)
            if not _enqueue(language, max_rounds):
                raise ValueError("learning already queued or running")
            return 202, {"learning": "queued"}
        case "GET", ["pending"]:
            return 200, store.pending()
        case "POST", ["pending", "propose"]:
            return 200, {"proposed": store.propose_pending(body.get("proposals"),
                                                           body.get("source", "agent"))}
        case "POST", ["pending", "wrong"]:
            agent.mark_wrong(body.get("prompt"), body.get("language"), body.get("answer"))
            return 200, {"queued": True}
        case "POST", ["pending", "discard"]:
            return 200, {"discarded": store.discard_pending(
                body.get("prompt"), Language(body.get("language")).code)}
        case "GET", ["v1", "models"]:
            return 200, {"object": "list", "data": [
                {"id": f"praxisml-{language.code}", "object": "model", "owned_by": "praxisml"}
                for language in store.languages()]}
    raise LookupError("not found")


def _text(content) -> str:
    """A chat message's text, whether it is a string or a list of parts."""
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content
                           if isinstance(part, dict) and part.get("type") == "text")
    if not isinstance(content, str):
        raise ValueError("message content must be text")
    return content


def _chat(body: dict) -> dict:
    """One answer to the last user message: the model has no memory of the
    conversation, each request stands alone. The model name picks the language
    (praxisml-it); any other name gets the default one."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    asked = [message for message in messages
             if isinstance(message, dict) and message.get("role") == "user"]
    if not asked:
        raise ValueError("no user message")
    model = body.get("model") if isinstance(body.get("model"), str) else ""
    code = model.removeprefix("praxisml-") if model.startswith("praxisml-") else None
    result = agent.ask(_text(asked[-1].get("content")), code)
    return {"id": f"chatcmpl-{time.time_ns()}", "created": int(time.time()),
            "model": f"praxisml-{result['language']}", "answer": result["answer"]}


# MCP tool -> (description, JSON schema of its arguments, how it maps to the API).
_STRING = {"type": "string"}
_LANGUAGE = {"type": "string", "description": "two-letter language code, such as it or en"}
_PAIRS = {"type": "array", "items": {
    "type": "object", "properties": {"prompt": _STRING, "response": _STRING},
    "required": ["prompt", "response"]}}
TOOLS = {
    "status": ("The languages the model speaks, how many lessons each was taught, the report "
               "of its last consolidation and whether it is learning now.",
               {}, [], lambda a: ("GET", ["languages"], {})),
    "ask": ("Ask the model something. It answers in one short sentence. When it does not "
            "know, or is not confident enough, 'known' is false and the request is queued "
            "for a teacher; a low-confidence answer comes back as 'guess'.",
            {"prompt": _STRING, "language": _LANGUAGE}, ["prompt"],
            lambda a: ("POST", ["ask"], a)),
    "teach": ("Teach the model the answer to one or more requests. Each response must be one "
              "short sentence. The model learns in the background, minutes later; teaching a "
              "request again replaces its answer.",
              {"language": _LANGUAGE, "lessons": _PAIRS,
               "source": {"type": "string", "description": "who is teaching, for retract"}},
              ["language", "lessons"],
              lambda a: ("POST", ["languages", a.get("language"), "lessons"], a)),
    "pending": ("Requests the model could not answer, or answered wrongly, waiting for a teacher.",
                {}, [], lambda a: ("GET", ["pending"], {})),
    "propose": ("Propose answers to pending requests for a person to confirm. Nothing is "
                "taught until they do.",
                {"proposals": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"prompt": _STRING, "language": _LANGUAGE, "response": _STRING},
                    "required": ["prompt", "language", "response"]}},
                 "source": _STRING}, ["proposals"],
                lambda a: ("POST", ["pending", "propose"], a)),
    "discard": ("Drop a pending request without teaching it.",
                {"prompt": _STRING, "language": _LANGUAGE}, ["prompt", "language"],
                lambda a: ("POST", ["pending", "discard"], a)),
    "wrong": ("Report an answer of the model as wrong: the request is queued for a teacher.",
              {"prompt": _STRING, "language": _LANGUAGE, "answer": _STRING},
              ["prompt", "language", "answer"],
              lambda a: ("POST", ["pending", "wrong"], a)),
    "learn": ("Consolidate the lessons of a language now, instead of waiting for the "
              "background learning.",
              {"language": _LANGUAGE}, ["language"],
              lambda a: ("POST", ["languages", a.get("language"), "learn"], {})),
    "retract": ("Remove every answer one source taught. The model then learns again from its "
                "starting weights, without those answers.",
                {"language": _LANGUAGE, "source": _STRING}, ["language", "source"],
                lambda a: ("POST", ["languages", a.get("language"), "retract"], a)),
}


def _mcp(message: dict):
    """One JSON-RPC message of the Model Context Protocol; None for a notification."""
    method, params = message.get("method"), message.get("params")
    params = params if isinstance(params, dict) else {}
    if "id" not in message:
        return None

    def reply(result=None, error=None):
        outcome = {"error": error} if error else {"result": result}
        return {"jsonrpc": "2.0", "id": message["id"], **outcome}

    if method == "initialize":
        return reply({"protocolVersion": MCP_PROTOCOL, "capabilities": {"tools": {}},
                      "serverInfo": {"name": "praxisml", "version": "0.1.0"}})
    if method == "ping":
        return reply({})
    if method == "tools/list":
        return reply({"tools": [
            {"name": name, "description": description,
             "inputSchema": {"type": "object", "properties": properties, "required": required}}
            for name, (description, properties, required, _) in TOOLS.items()]})
    if method == "tools/call":
        tool = TOOLS.get(params.get("name"))
        arguments = params.get("arguments")
        if tool is None or not isinstance(arguments, dict | None):
            return reply(error={"code": -32602, "message": "unknown tool or bad arguments"})
        try:
            _, result = _route(*tool[3](arguments or {}))
            failed = False
        except (ValueError, LookupError) as error:
            result, failed = {"error": str(error)}, True
        return reply({"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                      "isError": failed})
    return reply(error={"code": -32601, "message": "method not found"})


class Handler(BaseHTTPRequestHandler):
    token = None

    def _send(self, status: int, data: bytes, content_type: str, *headers) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _reply(self, status: int, value) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _reply_chat(self, body: dict) -> None:
        """An OpenAI chat completion, whole or as a one-piece stream: the
        answer is a sentence, there is nothing to stream token by token."""
        chat = _chat(body)
        answer = chat.pop("answer")
        if not body.get("stream"):
            return self._reply(200, {**chat, "object": "chat.completion", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": answer},
                 "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
        chunks = [{"role": "assistant", "content": answer}, {}]
        events = "".join("data: " + json.dumps(
            {**chat, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}]},
            ensure_ascii=False) + "\n\n" for delta in chunks) + "data: [DONE]\n\n"
        self._send(200, events.encode("utf-8"), "text/event-stream; charset=utf-8",
                   ("Cache-Control", "no-store"))

    def _is_remote(self) -> bool:
        """A request from another machine, directly or through a reverse proxy
        on this one (which adds X-Forwarded-For). Local tools call the loopback
        directly and need no token."""
        return bool(self.headers.get("X-Forwarded-For")) or not _is_loopback(self.client_address[0])

    def _handle(self) -> None:
        try:
            path = urlsplit(self.path).path
            if self.command == "GET" and path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8",
                                  ("Content-Security-Policy", PAGE_POLICY),
                                  ("X-Content-Type-Options", "nosniff"))
            if self._is_remote():
                if not self.token:
                    return self._reply(403, {"error": "set PRAXISML_TOKEN to accept remote requests"})
                given = self.headers.get("Authorization", "")
                if not hmac.compare_digest(given.encode(), f"Bearer {self.token}".encode()):
                    return self._reply(401, {"error": "unauthorized"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= MAX_BODY_BYTES:
                return self._reply(413, {"error": "body too large"})
            body = json.loads(self.rfile.read(length)) if length else {}
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            parts = [part for part in path.split("/") if part]
            if (self.command, parts) == ("POST", ["mcp"]):
                answer = _mcp(body)
                if answer is None:
                    return self._send(202, b"", "application/json")
                return self._reply(200, answer)
            if (self.command, parts) == ("POST", ["v1", "chat", "completions"]):
                return self._reply_chat(body)
            self._reply(*_route(self.command, parts, body))
        except LookupError as error:
            self._reply(404, {"error": str(error)})
        except ValueError as error:
            # json.JSONDecodeError is a ValueError too; its text only describes the body.
            self._reply(400, {"error": str(error)})
        except Exception:
            traceback.print_exc()
            self._reply(500, {"error": "internal error"})

    do_GET = do_POST = _handle

    def log_message(self, format, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), format % args))


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def serve(host: str, port: int, learning: bool = True) -> None:
    global _learning_enabled
    _learning_enabled = learning
    Handler.token = os.environ.get("PRAXISML_TOKEN")
    if not Handler.token and not _is_loopback(host):
        raise ValueError("set PRAXISML_TOKEN to listen outside the loopback interface")
    server = ThreadingHTTPServer((host, port), Handler)
    if learning:
        threading.Thread(target=_watch, daemon=True).start()
    print(f"praxisml listening on http://{host}:{port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
