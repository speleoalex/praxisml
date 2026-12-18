# PraxisML

A small language model that stays running and keeps learning. It answers in
one short sentence, says when it does not know, and learns what it is taught by
a person or by another agent, in the background.

It is the operational side of [PhysisML](https://github.com/speleoalex/PhysisML),
which stays the research project. PraxisML starts from PhysisML's weights and
curriculum (a 23.6M parameter GPT trained from zero, no pre-training on a large
corpus) and keeps only what PhysisML measured to work: replay of the curriculum
at every learning, loss on the answer only, a taught "I do not know", stopping
when learning stops paying, and guards before new weights replace the ones in
use. See [docs/feasibility.md](docs/feasibility.md) for the decisions, the
measures behind them and the limits.

## Requirements

Python 3.10 or later and PyTorch (`pip install torch`; on a machine without a
GPU the CPU wheel is enough). A PhysisML checkout with built weights is needed
once, to import a language. Tried on Linux; nothing in the code is specific to
it, but macOS and Windows are untried.

## Start

```bash
# Once per language: weights, vocabulary and curriculum from PhysisML
python3 -m praxisml import ~/git/PhysisML --lang it

python3 -m praxisml ask "cos è il cane?" --lang it
python3 -m praxisml ask "cos è un cocomero?" --lang it     # "non lo so.", queued
python3 -m praxisml pending
python3 -m praxisml teach "cos è un cocomero?" "il cocomero è un cibo." --lang it
python3 -m praxisml learn --lang it                        # minutes, see below
python3 -m praxisml list
```

Data lives in `PRAXISML_HOME` (default `~/.praxisml`), one folder per language.
With one language imported `--lang` can be left out of `ask`; with several,
give it or set `PRAXISML_LANGUAGE`.

Every command prints JSON. `teach --file lessons.jsonl` reads one
`{"prompt": ..., "response": ...}` per line; `--source` says who is teaching,
and `retract --lang it --source NAME` removes everything that source taught.

## As a service

```bash
python3 -m praxisml serve            # http://127.0.0.1:8766
```

The server learns by itself: a minute after the last lesson it consolidates
them, one language at a time, while the weights in use keep answering.
`--no-learning` only answers and collects lessons. Outside the loopback it
requires `PRAXISML_TOKEN`, sent as `Authorization: Bearer ...`; so does a
request that arrives through a reverse proxy.

Three ways in, the same operations:

| | |
|---|---|
| Web page | `GET /`: ask, teach what is pending, see what was learned. Italian and English, light and dark |
| JSON API | `POST /ask`, `GET /languages`, `POST /languages/it/lessons`, `POST /languages/it/learn`, `POST /languages/it/retract`, `GET /pending`, `POST /pending/propose`, `POST /pending/wrong`, `POST /pending/discard` |
| MCP | `POST /mcp` (Streamable HTTP). Tools: `status`, `ask`, `teach`, `pending`, `propose`, `discard`, `wrong`, `learn`, `retract` |
| OpenAI-compatible chat | `GET /v1/models`, `POST /v1/chat/completions` with model `praxisml-it`. It answers the last user message; the conversation before it is ignored |

```bash
curl -s -X POST http://127.0.0.1:8766/ask -H 'Content-Type: application/json' \
     -d '{"prompt": "cos è il cane?", "language": "it"}'
curl -s -X POST http://127.0.0.1:8766/languages/it/lessons -H 'Content-Type: application/json' \
     -d '{"lessons": [{"prompt": "chi sei?", "response": "sono praxisml."}], "source": "me"}'
```

In [myagent](https://github.com/speleoalex/myagent), add it under Tools, MCP
servers, as an HTTP server at `http://127.0.0.1:8766/mcp`. To talk to it as a
model, add an OpenAI-compatible backend at `http://127.0.0.1:8766/v1`. It
cannot use tools, so it is a model to talk to, not one to drive an agent.

[deploy/praxisml.service](deploy/praxisml.service) is a systemd unit for a
small device.

## How it learns

A lesson is a request and its one-sentence answer. Lessons are written the way
the curriculum is: lower case, no apostrophes (`cos è`, `l ape`); `teach`
converts them.

A consolidation trains on batches made of the lessons, of the curriculum, and
of requests whose honest answer is not knowing. After every round of 60 steps
it measures three things:

- **lessons**: how many are answered exactly as taught;
- **retention**: 100 curriculum requests, the same at every consolidation;
- **honesty**: 24 requests about nouns nobody ever mentioned, answered by not
  knowing.

It stops when every lesson is known, or after three rounds without progress.
The new weights are adopted only if retention lost at most 3 points and honesty
at most 10. Otherwise the weights in use stay and the attempt is kept in the
report as `rejected`.

A lesson replaces what the curriculum said about the same request. A lesson
that says what a noun is also removes the places where the curriculum taught
not to know that noun. After a retraction, learning starts again from the
imported weights, so the retracted answers do not stay in the model.

## What to expect

Measured on 2026-12-03 with PhysisML's Italian weights (level 13), on a laptop
CPU with 8 threads.

| | |
|---|---|
| Curriculum answered exactly, before any lesson | 913 of 978 requests sampled (93.4%) |
| 8 lessons, 3 about new nouns | all known after 360 steps, 10 min 26 s |
| Retention, before and after | 95% and 92% |
| Honesty, before and after | 92% and 96% |
| 5 lessons, none about a new noun | all known after 240 steps, 6 min 44 s; honesty 100% |
| One answer | about 0.1 s |

On a Raspberry Pi 4 with 2 GB one answer takes 1 to 2 seconds and one training
step about four times the laptop's (measured on a larger batch than the real
ones). A consolidation of 8 lessons there took two hours, with a second one running
beside it for half the time and the board throttled by heat (no heatsink): a
device with a heatsink, learning one consolidation at a time, should do better.

After those 8 lessons, answers to requests nobody taught:

```
cosa è un cocomero?                 il cocomero è un cibo.        a new phrasing, right
che ora è?                          non ho un orologio.           a new phrasing, right
cos è un martello?                  non lo so.                    honest
spegni la luce                      accendo la luce.              wrong, and sure of it
qual è la capitale della francia?   non lo so.                    a malformed guess (0.32), queued
il cocomero è un cibo?              non lo so.                    the fact was taught in one form only
```

## Limits

- It knows the small language of PhysisML's curriculum and what it is taught,
  nothing else. It is not a general model.
- An answer below 0.5 of confidence is treated as a guess: the request gets
  "non lo so." (or "i do not know.") and waits in `pending`, and the guess comes
  back as `guess`. That catches most nonsense and answers in the wrong language,
  and turns away about 1 right answer in 100 (docs/feasibility.md).
- A request close to a taught one can get the taught answer, wrong and with
  confidence. The web page and the `wrong` tool send such an answer to the
  pending queue. Whoever acts on an answer must check it.
- One sentence in, one sentence out, no memory of the conversation. Answers of
  two sentences in the curriculum (level 10) come out cut at the first.
- Teaching new nouns pushes the model to invent a class for every unknown noun.
  The rehearsal of not knowing holds it back, at the measured dosage and for 3
  new nouns; more nouns at once were not measured, and the honesty guard is
  what protects the weights in use.
- Honesty is measured on one phrasing (`cos è un X?`). PhysisML found that one
  phrasing overstates it.
- Learning is slow: hundreds of steps for a few lessons.

## Tests

```bash
python3 -m unittest discover -s tests     # about 15 s, on a toy model
```
