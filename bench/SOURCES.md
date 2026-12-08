# CANDID bench — data sources (design of record: option-set recall across the evaluation/simulation boundary)

All rows below were fetched 2026-10-05 over the proxy-bypass route
(`nx`: unsets the LLM-only `HTTPS_PROXY`/`HTTP_PROXY`) and every HTTP
status was observed directly. Fixture golds are verbatim source rows;
nothing was invented — see the per-family derivation rule. Dev fixtures:
`fixtures/*.jsonl`, 8 rows each (48 total, ~30 KB), built by
`build_fixtures.py` from the raw `rows` payloads.

Task-type tags cite the evidence lane's boundary reasoning
(`scratch-K03-simulation-tasks/notes.md`): *evaluation* = the right option
can be judged from what the input describes; *simulation* = the right
option depends on computing or predicting something NOT in the input.

## Evaluation-type (judge from the input)

### sst2 — Stanford Sentiment Treebank, binary
- HF id: `stanfordnlp/sst2`, config `default`, split `validation` (872 rows total).
- Revision: dataset sha `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb` (HF API, HTTP 200).
- Licence: `unknown` per HF `cardData` (HTTP 200); upstream SST-2 (Socher et al.) ships with no explicit licence — recorded as unknown, not assumed.
- Endpoint: `https://datasets-server.huggingface.co/rows?dataset=stanfordnlp%2Fsst2&config=default&split=validation&offset=0&length=8` — HTTP 200.
- Observed schema: `{idx: int32, sentence: string, label: ClassLabel(names=["negative","positive"])}`; sample row 0: `it 's a charming and often affecting journey .` → label 1.
- Fixture mapping: `input` = sentence, `gold_answer` = label name, `gold_option_set` = `["negative","positive"]` (the source's own label inventory, so R@K is exact).
- Type evidence: sentiment classification is the decision-model regime the literature scores at 95–99% (judgement, not prediction).

### arc_challenge — AI2 Reasoning Challenge, Challenge split
- HF id: `allenai/ai2_arc`, config `ARC-Challenge`, split `test` (1172 rows total).
- Revision: sha `210d026faf9955652af8916fad021475a3f00453` (HF API, HTTP 200).
- Licence: `cc-by-sa-4.0` (HF `cardData`, HTTP 200).
- Endpoint: `.../rows?dataset=allenai%2Fai2_arc&config=ARC-Challenge&split=test&offset=0&length=8` — HTTP 200.
- Observed schema: `{id, question, choices{text[], label[]}, answerKey}`; sample: `Mercury_7175875`, answerKey `C` = "Planetary days will become shorter."
- Fixture mapping: `input` = question, `gold_answer` = choice text at `answerKey`, `gold_option_set` = all 4 choice texts in source order.
- Type evidence: grade-school science MCQ answered by judging the stem against the options (evaluation side of the boundary).

### hellaswag — commonsense NLI endings
- HF id: `Rowan/hellaswag` (note: `hellaswag` now redirects here — `GET /api/datasets/hellaswag` returns a redirect to `/api/datasets/Rowan/hellaswag`, observed via `nx curl`), config `default`, split `validation` (10042 rows total).
- Revision: sha `218ec52e09a7e7462a5400043bb9a69a41d06b76` (HF API, HTTP 200).
- Licence: `cardData` is null on this mirror (HTTP 200) — recorded as unknown on the mirror; upstream HellaSwag (Zellers et al., 2019) is MIT-licensed (not re-verified this lane).
- Endpoint: `.../rows?dataset=Rowan%2Fhellaswag&config=default&split=validation&offset=0&length=8` — HTTP 200.
- Observed schema: `{ind, activity_label, ctx_a, ctx_b, ctx, endings[4], source_id, split, split_type, label}`; sample row 0: ctx "A man is sitting on a roof. he", label "3" → "starts pulling up roofing on a roof."
- Fixture mapping: `input` = ctx, `gold_answer` = `endings[int(label)]`, `gold_option_set` = all 4 endings in source order.
- Type evidence: the correct ending is judged from the described situation; HellaSwag is listed at 95–99% for the decision-model class (judgement regime).

## Simulation-type (compute / predict the undescribed)

### gsm8k — grade-school math word problems
- HF id: `openai/gsm8k`, config `socratic`, split `test` (1319 rows total).
- Revision: sha `740312add88f781978c0658806c59bc2815b9866` (HF API, HTTP 200).
- Licence: `mit` (HF `cardData`, HTTP 200).
- Endpoint: `.../rows?dataset=openai%2Fgsm8k&config=socratic&split=test&offset=0&length=8` — HTTP 200.
- Observed schema: `{question, answer}` where `answer` is a socratic trace ending in `#### <number>`; sample: Janet's ducks → `#### 18`. All 8 sampled golds are integers (`18, 3, 70000, 540, 20, 64, 260, 160`).
- Fixture mapping: `input` = question, `gold_answer` = number after `#### ` (regex `####\s*(.+)`, non-numeric rows rejected, none observed); `gold_option_set` = synthetic distractors by documented rule `[n, n+1, n-1 (if >= 0), 2n, n+10]` as strings, deduped, gold first. Distractors are derived, the gold is verbatim.
- Type evidence: the answer is not stated in the input and must be computed; the class has no published encoder baseline here and collapses on such tasks (GSM-Symbolic renumbering drops every model).

### cruxeval — code execution prediction
- HF id: `cruxeval-org/cruxeval`, config `default`, split `test` (800 rows total).
- Revision: sha `b96af0450242eb4da433032b90998f25588a5d0f` (HF API, HTTP 200).
- Licence: `mit` (HF `cardData`, HTTP 200).
- Endpoint: `.../rows?dataset=cruxeval-org%2Fcruxeval&config=default&split=test&offset=0&length=8` — HTTP 200.
- Observed schema: `{code, input, output, id}`; sample `sample_0`: `f(nums)` frequency-sort, input `[1, 1, 3, 1, 3, 1]` → output `[(4, 1), ...]`.
- Fixture mapping: `input` = `"Predict the output of f for the given input.\n\n<code>\n\nInput: <input>"`, `gold_answer` = output verbatim; `gold_option_set` = gold + outputs of the next 3 fixture rows (cyclic retrieved negatives — real labels only, no invention).
- Type evidence: output prediction requires simulating the interpreter; GPT-4+CoT 75/81 vs CodeLlama-34B 50/46 with no encoder baseline published (format incompatibility is itself boundary evidence).

### humaneval — function synthesis against hidden tests
- HF id: `openai/openai_humaneval`, config `openai_humaneval`, split `test` (164 rows total).
- Revision: sha `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` (HF API, HTTP 200).
- Licence: `mit` (HF `cardData`, HTTP 200).
- Endpoint: `.../rows?dataset=openai%2Fopenai_humaneval&config=openai_humaneval&split=test&offset=0&length=8` — HTTP 200.
- Observed schema: `{task_id, prompt, canonical_solution, test, entry_point}`; sample `HumanEval/0` `has_close_elements`.
- Fixture mapping: `input` = prompt verbatim, `gold_answer` = canonical_solution verbatim; `gold_option_set` = gold + canonical solutions of the next 3 fixture tasks (cyclic retrieved negatives — real labels only).
- Type evidence: passing hidden execution tests requires predicting runtime behaviour, the simulation regime (cf. SWE-bench/LiveCodeBench execution-loop family).

## What was NOT used, and why
- `maveriq/bigbenchhard` (BBH): reachable (splits listed, HTTP 200) but held as backup; HumanEval gives a cleaner simulation-type representative and six families already straddle the boundary 3/3.
- `stanfordnlp/sst2` and `hellaswag` without `config=default`, and `cruxeval-org/cruxeval` without `config=default`, return HTTP 422 from datasets-server (wrong/missing config param) — the exact working URLs above include `config=default`.
- `raw.githubusercontent.com/openai/grade-school-math/.../example_model_preds.jsonl`: HTTP 404 (path does not exist); HF `openai/gsm8k` used instead.
- `api.github.com/repos/karthikv792/planbench`: HTTP 404; `api.github.com/repos/valmeekam/planbench`: HTTP 404. PlanBench instances were therefore not embedded as a seventh family — no labels fabricated. (GitHub code search for "planbench" returns 14 repos including `JiayuJeff/PlanBench-XL`, unverified as a data source.)
- `export.arxiv.org/api/query` returned empty over this route during the session (K03 already verified the simulation-task map from arxiv abs pages + OpenAlex, so no claim here depends on it).
