"""End to end on a toy language: a tiny model with random weights stands in for
the PhysisML ones, so the tests need no checkpoint and run in seconds."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch

from praxisml import agent, learner, server, store
from praxisml.model import GPT
from praxisml.store import Language
from praxisml.tokenizer import Tokenizer

EOS_ID = 258
CURRICULUM = [("cos è il cane?", "il cane è un animale."), ("cos è il pane?", "il pane è un cibo."),
              ("cos è un falco?", "non lo so."), ("bravo! cos è un falco?", "non lo so."),
              ("il cane è un animale, questo è un falco", "cos è un falco?"),
              ("come ti chiami?", "physisml!")]


def make_language(code: str = "it") -> Language:
    """A language folder as `import` leaves it, with a model small enough to
    learn a few sentences in seconds."""
    language = Language(code)
    language.directory.mkdir(parents=True)
    vocab = {str(token): bytes([token]).hex() for token in range(256)}
    # One merge, to exercise it: "c" + "a" -> 256, then 256 + "n" -> 257.
    vocab.update({"256": b"ca".hex(), "257": b"can".hex(), str(EOS_ID): b"<|EOS|>".hex()})
    (language.directory / "tokenizer.json").write_text(json.dumps({
        "vocab": vocab, "merges": [[99, 97, 256], [256, 110, 257]],
        "special_tokens": {"<|EOS|>": EOS_ID}}))
    (language.directory / "language.json").write_text(json.dumps({
        "name": "Italian", "admission": "non lo so.",
        "admission_pattern": r"\bnon\s+(?:lo\s+)?so\b",
        "question_pattern": r"\b(?:cosa|cos|che)\s+(?:è|e)\s+(?:un|una|uno|il|la|lo|l)?\s*([a-zàèéìòù]{3,})"}))
    with open(language.directory / "curriculum.jsonl", "w", encoding="utf-8") as stream:
        for prompt, response in CURRICULUM:
            stream.write(json.dumps({"prompt": prompt, "response": response, "level": 0}) + "\n")
    torch.manual_seed(0)
    model = GPT(vocab_size=300, active_vocab_size=259, d_model=64, n_heads=4, n_layers=2,
                d_ff=128, max_seq_len=129)
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            torch.nn.init.normal_(module.weight, std=0.02)
    model.save(language.base_path)
    return language


class PraxisMLTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        os.environ["PRAXISML_HOME"] = self.directory.name
        self.addCleanup(os.environ.pop, "PRAXISML_HOME")
        os.environ.pop("PRAXISML_LANGUAGE", None)
        agent._models.clear()
        self.language = make_language()
        # A random toy model has everything to learn: PhysisML's gentle rate
        # is for weights that already know a language.
        for name, value in (("LEARNING_RATE", 3e-3), ("ROUND_STEPS", 40)):
            self.addCleanup(setattr, learner, name, getattr(learner, name))
            setattr(learner, name, value)

    def test_tokenizer_merges_and_round_trip(self):
        tokenizer = self.language.tokenizer()
        self.assertEqual(tokenizer.encode("can e<|EOS|>"), [257, 32, 101, EOS_ID])
        text = "il cane è un animale."
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_normalize_matches_the_curriculum_form(self):
        self.assertEqual(store.normalize("  Cos'è  l’Ape? "), "cos è l ape?")

    def test_teach_checks_and_normalizes(self):
        self.assertEqual(self.language.teach(
            [{"prompt": "Cos'è un Melone?", "response": "Il melone è un cibo"}], "user"), 1)
        self.assertEqual(self.language.lessons(),
                         {"cos è un melone?": {"response": "il melone è un cibo.", "source": "user"}})
        for bad in ([{"prompt": "x", "response": "uno. due."}], [{"prompt": "", "response": "x"}],
                    [{"prompt": "x " * 200, "response": "x"}], [{"prompt": "x"}], "no"):
            with self.assertRaises(ValueError):
                self.language.teach(bad, "user")

    def test_lessons_replace_what_the_curriculum_said(self):
        self.language.teach([{"prompt": "come ti chiami?", "response": "mi chiamo praxisml."},
                             {"prompt": "cos è un falco?", "response": "il falco è un animale."}], "user")
        lessons, replay = self.language.material()
        self.assertEqual(len(lessons), 2)
        # The same request under a prefix, and every admission about the noun, go too.
        self.assertEqual(replay, CURRICULUM[:2])

    def test_retract_gives_back_what_was_replaced(self):
        self.language.teach([{"prompt": "a", "response": "uno."}], "first")
        self.language.teach([{"prompt": "a", "response": "due."}, {"prompt": "b", "response": "tre."}], "second")
        self.assertEqual(self.language.retract("second"), 2)
        self.assertEqual(self.language.lessons(), {"a": {"response": "uno.", "source": "first"}})
        self.assertEqual(self.language.retract("nobody"), 0)

    def test_unknown_answers_wait_for_a_teacher(self):
        self.assertTrue(self.language.is_unknown("non lo so."))
        self.assertTrue(self.language.is_unknown("cos è un falco?"))
        self.assertFalse(self.language.is_unknown("il cane è un animale."))
        store.add_pending("cos è un melone?", "it", "non lo so.")
        self.assertEqual(store.propose_pending(
            [{"prompt": "Cos'è un melone?", "language": "it", "response": "il melone è un cibo"}], "bot"), 1)
        self.assertEqual(store.pending()[0]["proposal"],
                         {"response": "il melone è un cibo.", "source": "bot"})
        agent.mark_wrong("cos è il cane?", "it", "il cane è un cibo.")
        self.assertEqual(len(store.pending()), 2)
        self.language.teach([{"prompt": "cos è un melone?", "response": "il melone è un cibo."}], "web")
        self.assertEqual([row["prompt"] for row in store.pending()], ["cos è il cane?"])
        self.assertEqual(store.discard_pending("Cos'è il cane?", "it"), 1)

    def test_a_guess_is_not_an_answer(self):
        # Random weights: every answer is far below the minimum confidence.
        result = agent.ask("cos è il cane?", "it")
        self.assertLess(result["confidence"], agent.MIN_CONFIDENCE)
        self.assertEqual((result["known"], result["answer"]), (False, "non lo so."))
        self.assertIn("guess", result)
        self.assertEqual(store.pending()[0]["said"], result["guess"])

    def test_learns_the_lessons_and_adopts_them(self):
        lessons = [{"prompt": "cos è un melone?", "response": "il melone è un cibo."},
                   {"prompt": "chi sei?", "response": "sono praxisml."}]
        self.language.teach(lessons, "user")
        self.assertTrue(self.language.needs_learning(0))
        report = learner.consolidate(self.language, max_rounds=12)
        self.assertTrue(report["adopted"], report)
        self.assertEqual(report["after"]["lessons"], 1.0, report)
        self.assertFalse(self.language.needs_learning(0))
        answer = agent.ask("Chi sei?", "it")
        self.assertEqual((answer["known"], answer["answer"]), (True, "sono praxisml."))
        # Nothing new to learn: the weights are left alone.
        modified = self.language.model_path.stat().st_mtime_ns
        self.assertEqual(learner.consolidate(self.language)["steps"], 0)
        self.assertEqual(self.language.model_path.stat().st_mtime_ns, modified)

    def test_retracted_lessons_leave_the_weights(self):
        self.language.teach([{"prompt": "chi sei?", "response": "sono praxisml."}], "first")
        self.language.teach([{"prompt": "cos è un melone?", "response": "il melone è un cibo."}], "second")
        self.assertTrue(learner.consolidate(self.language, max_rounds=12)["adopted"])
        os.utime(self.language.model_path, (1, 1))
        self.language.retract("second")
        self.assertTrue(self.language.needs_learning(0))
        report = learner.consolidate(self.language, max_rounds=12)
        self.assertTrue(report["from_imported_weights"] and report["adopted"], report)
        self.assertNotEqual(agent.ask("cos è un melone?", "it")["answer"], "il melone è un cibo.")
        self.assertEqual(agent.ask("chi sei?", "it")["answer"], "sono praxisml.")
        os.utime(self.language.model_path, (1, 1))
        self.language.retract("first")
        self.assertTrue(learner.consolidate(self.language)["adopted"])
        self.assertFalse(self.language.model_path.exists())
        self.assertFalse(self.language.needs_learning(0))

    def test_a_consolidation_that_forgets_is_not_adopted(self):
        self.language.teach([{"prompt": "chi sei?", "response": "sono praxisml."}], "user")
        # No round can keep the curriculum better than it was known before.
        self.addCleanup(setattr, learner, "MAX_RETENTION_DROP", learner.MAX_RETENTION_DROP)
        learner.MAX_RETENTION_DROP = -2.0
        report = learner.consolidate(self.language, max_rounds=3)
        self.assertFalse(report["adopted"])
        self.assertFalse(self.language.model_path.exists())
        self.assertEqual(self.language.report()["rejected"]["lessons_hash"], report["lessons_hash"])
        self.assertFalse(self.language.needs_learning(0))


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        os.environ["PRAXISML_HOME"] = self.directory.name
        self.addCleanup(os.environ.pop, "PRAXISML_HOME")
        agent._models.clear()
        make_language()
        server.Handler.token = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method: str, path: str, body=None, headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.server.server_port}/{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None, headers=headers or {})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    def test_api(self):
        status, body = self.call("GET", "languages")
        self.assertEqual((status, json.loads(body)[0]["language"]), (200, "it"))
        status, body = self.call("POST", "languages/it/lessons",
                                 {"lessons": [{"prompt": "chi sei?", "response": "sono praxisml"}]})
        self.assertEqual((status, json.loads(body)), (200, {"taught": 1}))
        self.assertEqual(self.call("POST", "languages/xx/lessons", {"lessons": []})[0], 404)
        self.assertEqual(self.call("POST", "languages/../lessons", {"lessons": []})[0], 400)
        self.assertEqual(self.call("POST", "ask", {"prompt": 3})[0], 400)
        self.assertEqual(self.call("GET", "nowhere")[0], 404)
        status, body = self.call("GET", "")
        self.assertEqual(status, 200)
        self.assertIn("<title>PraxisML</title>", body)

    def test_remote_requests_need_the_token(self):
        forwarded = {"X-Forwarded-For": "203.0.113.7"}
        self.assertEqual(self.call("GET", "languages", headers=forwarded)[0], 403)
        server.Handler.token = "secret"
        self.assertEqual(self.call("GET", "languages", headers=forwarded)[0], 401)
        self.assertEqual(self.call("GET", "languages", headers={
            **forwarded, "Authorization": "Bearer secret"})[0], 200)
        self.assertEqual(self.call("GET", "", headers=forwarded)[0], 200)

    def test_mcp(self):
        def rpc(method, params=None, **extra):
            status, body = self.call("POST", "mcp", {"jsonrpc": "2.0", "method": method,
                                                    "params": params or {}, **extra})
            return status, json.loads(body) if body else None

        status, reply = rpc("initialize", id=1)
        self.assertEqual((status, reply["result"]["serverInfo"]["name"]), (200, "praxisml"))
        self.assertEqual(rpc("notifications/initialized"), (202, None))
        tools = rpc("tools/list", id=2)[1]["result"]["tools"]
        self.assertEqual({tool["name"] for tool in tools}, set(server.TOOLS))
        reply = rpc("tools/call", {"name": "teach", "arguments": {
            "language": "it", "lessons": [{"prompt": "chi sei?", "response": "sono praxisml."}],
            "source": "bot"}}, id=3)[1]["result"]
        self.assertEqual((reply["isError"], json.loads(reply["content"][0]["text"])),
                         (False, {"taught": 1}))
        reply = rpc("tools/call", {"name": "ask", "arguments": {"prompt": "x", "language": "zz"}},
                    id=4)[1]["result"]
        self.assertTrue(reply["isError"])
        self.assertEqual(rpc("tools/call", {"name": "nope"}, id=5)[1]["error"]["code"], -32602)
        self.assertEqual(rpc("unknown", id=6)[1]["error"]["code"], -32601)

    def test_chat_completions(self):
        messages = [{"role": "system", "content": "ignored"},
                    {"role": "user", "content": [{"type": "text", "text": "Chi sei?"}]}]
        status, body = self.call("POST", "v1/chat/completions",
                                 {"model": "praxisml-it", "messages": messages})
        reply = json.loads(body)
        self.assertEqual((status, reply["model"]), (200, "praxisml-it"))
        self.assertIsInstance(reply["choices"][0]["message"]["content"], str)
        status, body = self.call("POST", "v1/chat/completions",
                                 {"model": "anything", "stream": True, "messages": messages})
        self.assertEqual(status, 200)
        self.assertTrue(body.rstrip().endswith("data: [DONE]"))
        self.assertEqual(self.call("POST", "v1/chat/completions", {"messages": []})[0], 400)
        status, body = self.call("GET", "v1/models")
        self.assertEqual(json.loads(body)["data"][0]["id"], "praxisml-it")


class ImportTest(unittest.TestCase):
    def test_import_from_a_physisml_checkout(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as checkout:
            os.environ["PRAXISML_HOME"] = str(Path(home) / "data")
            self.addCleanup(os.environ.pop, "PRAXISML_HOME")
            source = make_language("it")
            root = Path(checkout)
            level = root / "models" / "checkpoints" / "it" / "level_1"
            level.mkdir(parents=True)
            os.replace(source.base_path, level / "final_dreamed.pt")
            os.replace(source.directory / "tokenizer.json", level / "tokenizer.json")
            for number, rows in ((0, CURRICULUM[:3]), (1, [("cos è il cane?", "il cane è un amico.")])):
                folder = root / "training_files" / "it" / str(number)
                folder.mkdir(parents=True)
                with open(folder / "qa_pairs.jsonl", "w", encoding="utf-8") as stream:
                    for prompt, response in rows:
                        stream.write(json.dumps({"prompt": prompt, "response": response}) + "\n\n")
            profile = json.loads((source.directory / "language.json").read_text())
            (root / "training_files" / "it" / "language.json").write_text(json.dumps(
                {"name": profile.pop("name"), "surface": profile}))
            os.environ["PRAXISML_HOME"] = str(Path(home) / "imported")
            info = store.import_physisml(checkout, "it")
            self.assertEqual((info["curriculum"], info["lessons"]), (3, 0))
            imported = Language("it").require()
            # The later level's answer to the same request wins.
            self.assertIn(("cos è il cane?", "il cane è un amico."), imported.curriculum())
            self.assertIsInstance(Tokenizer(imported.directory / "tokenizer.json"), Tokenizer)
            with self.assertRaises(ValueError):
                store.import_physisml(checkout, "it")
            with self.assertRaises(ValueError):
                store.import_physisml(checkout, "en")


if __name__ == "__main__":
    unittest.main()
