# Feasibility plan

Status on 2026-12-03. Measured results for use are in the
[README](../README.md#what-to-expect), which is their only source; this file
keeps the decisions and the measures that led to them.

## Goal

A PhysisML that has only the operational part: the model stays running, answers,
admits what it does not know, and is taught by a person or by another agent
(myagent) through an MCP server. Through an OpenAI-compatible endpoint it can
also be talked to.

PhysisML stays the research project. [Praxis](https://github.com/speleoalex/praxis)
(one tiny model per skill) is a separate project.

## What comes from PhysisML

| From PhysisML | Here |
| --- | --- |
| `TorchGPT`, 23.6M parameters, and its weights | `praxisml/model.py`; the weights are imported, never retrained from zero |
| Byte-level BPE vocabulary | `praxisml/tokenizer.py`, encode and decode only |
| The curriculum's gold pairs, levels 0 to 13 | `curriculum.jsonl`, replayed at every consolidation |
| Replay as the anti-forgetting method (exp_i) | most of every batch |
| Loss on the answer only, separator inside the answer | `learner._tensors` |
| A taught "I do not know" and the question back (levels 12, 13) | `Language.is_unknown`, the `pending` queue |
| Stop on plateau, restore the best state | `learner.consolidate` |
| Guards before adopting a batch (retention, honesty) | adopted only inside both tolerances |
| Retraction of an admission, all of a noun or none | `Language.material` |
| Retraction of a batch | `retract` by source, then learning from the imported weights |

Not taken: the affect system, the dynamic vocabulary, EWC, the teacher that
generates the curriculum, the build from level 0, every experiment and report.
The measures that stay are the ones the service needs to decide: lessons known,
retention, honesty.

## Where it differs from PhysisML, and why

- **Batched SFT instead of the dream's phases.** PhysisML's dream is corpus
  replay as text, then SFT, memory replay and REM, one pair per step. Here one
  loop trains batches of 16 pairs. It is simpler and it is not what PhysisML
  measured, so its parameters were measured again (below).
- **The answer ends at the first closed sentence.** PhysisML's published scores
  set the stop from the length of the gold answer, which a free request does
  not have. Measured on 978 curriculum requests: PhysisML's free-request rule
  85.1%, stopping only at the end-of-answer token 77.7%, stopping at the first
  sentence end 93.4%.
- **No affect modulation** when answering: plain greedy decoding.
- **A minimum confidence.** PhysisML does not refuse an answer it is unsure of.
  Here an answer whose least likely token is below 0.5 is a guess: the request
  gets the admission and waits in `pending`, with the guess beside it.

## Measures behind the minimum confidence

Imported weights; 600 curriculum requests per language, 200 requests in the
other language, 70 unseen nouns, 20 free requests. Count of answers below each
threshold, among those the model gave as known:

| | Italian, below 0.5 | English, below 0.5 | below 0.6 (it, en) |
| --- | --- | --- | --- |
| right curriculum answers | 3 of 533 | 6 of 447 | 10, 15 |
| wrong curriculum answers | 6 of 38 | 15 of 93 | 16, 27 |
| requests in the other language | 95 of 102 | 63 of 114 | 99, 81 |
| free requests | 11 of 14 | 8 of 14 | 12, 11 |
| unseen nouns not admitted | 4 of 10 | 7 of 13 | 7, 8 |

After 8 lessons the lessons were answered at 0.62 to 0.93, and the one lesson
learned on the device at 0.76 (at 0.44 when asked with an extra word, and
answered misspelled). Confident wrong answers near a taught one stay
(`spegni la luce`, 0.78): the threshold catches nonsense, not a wrong lesson
applied to a close request.

## Measures behind the learning parameters

Italian weights, 8 lessons (3 about new nouns), laptop CPU.

| Learning rate, lessons in a batch of 16 | Result |
| --- | --- |
| 2e-5 (PhysisML's dream rate), 8 | no lesson known after 90 steps |
| 3e-4, 8 | all known after 120 steps, retention from 95% to 75% |
| 1e-4, 8 | all known after 240 steps, retention down to 87% then back to 92% |
| 1e-4, 4 | all known after 300 steps, retention between 93% and 96% |

That last setting took honesty about unseen nouns from 9 of 10 to none
(`cos è un martello?` answered `il tamburo è un oggetto.`). PhysisML measured
the same cost when closing a batch. Rehearsing not knowing, in every batch:

| Rehearsed, share of the batch | Honesty (92% before) | Lessons |
| --- | --- | --- |
| the curriculum's admissions, 4 of 16 | 25% after 3 rounds | 4 of 8, rejected |
| plus 46 nouns never mentioned, 4 of 16 | 58% after 4 rounds | 5 of 8, rejected |
| the same, 7 of 16 | 96% | 8 of 8 after 360 steps, retention 92%, adopted |

With 5 lessons and no new noun, honesty stayed at 96% or above without the
heavier rehearsal.

## Limits

See the README. The one that shapes the roadmap: every lesson costs hundreds of
steps on 23.6M parameters, and new nouns are spelled wrong for several rounds
(`cocomero` came out as `rospoma`) before they are learned.

## Open risks

- The learning parameters come from one set of 8 lessons in Italian, one run
  each. Larger batches of lessons, many new nouns at once, and English are not
  measured.
- Honesty is probed with 24 nouns in one phrasing.
- A consolidation on a Raspberry Pi 4 (2 GB, 3 threads, no heatsink) was timed
  only next to a second one: the same 8 lessons took 8 rounds and 7217 s, while
  for an hour of it the service consolidated one lesson taught from the web page
  (120 steps, 3722 s). The board stayed at 83-84 °C and throttled. Each round
  ended with the 8 lessons all known at round 5 and retention at 90-91%, against
  92% on the laptop. A clean time on a cooled board is still to be taken.
- Lessons written by an agent can be wrong and will be learned with confidence.
  Proposals wait for a person; `retract` by source undoes a bad teacher.
- The default parameters do not always adopt 8 lessons. On 2026-12-04 the
  same 8 lessons on the laptop were all known from round 5, but no round held
  retention (88-91% against 92% needed) and honesty together, so nothing was
  adopted after 8 rounds and 1125 s. The same run on the device was adopted
  (retention 91% there against 95% before, inside the tolerance by one
  request); the run measured on 2026-12-03 was adopted at 92%. The retention
  tolerance sits at the edge of what 8 lessons cost.
- Many consolidations in a row were not measured: retention and honesty are
  compared with the weights in use, so a slow drift across adoptions would pass.

## Next steps, in order

1. Time a consolidation on the device alone, once it has a heatsink
   (one runs on a Raspberry Pi 4 since 2026-12-03).
2. Compare retention and honesty with the imported weights too, to catch drift
   across adoptions.
3. Measure English and a batch of 30 or more lessons.
4. Connect myagent: the MCP server, and a task that proposes answers for
   `pending`.
5. Probe honesty in more than one phrasing.
