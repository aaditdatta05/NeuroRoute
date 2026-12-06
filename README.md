# NeuroRoute

NeuroRoute is an adaptive AI execution engine with a Streamlit interface. It routes each request to a fast model, a reasoning model, retrieval, a deterministic tool, or independent verification. It records the decision, answer, and execution steps in SQLite. The Playground can replay the same query in adaptive and fixed-model modes for a side-by-side comparison.

## Start the app

From the project directory in PowerShell, using Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[ui,retrieval,test]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. A fresh setup starts with the `mock` provider. Calculator and document operations run locally. Model text in mock mode is fixture output.

## Run real inference

Copy [`.env.example`](.env.example) to `.env` to save local settings. Process environment variables take precedence. Restart the app after updating `.env`.

| Provider | Configuration |
| --- | --- |
| `mock` | No credentials. Exercises routing, trace recording, and the benchmark harness. |
| `local` | Set `NEUROROUTE_PROVIDER=local` or select Local in Settings. The default local roles use SmolLM2 135M for fast responses and verification and SmolLM2 360M for capable responses. First use can download about 1 GB of weights. |
| `openai-compatible` | Set `NEUROROUTE_PROVIDER=openai-compatible`, `NEUROROUTE_ENDPOINT`, `NEUROROUTE_API_KEY`, and the fast, capable, and verifier model IDs. Use a distinct verifier for independent checks. The endpoint must support Chat Completions and `max_completion_tokens`. |

The first document upload loads the configured Sentence Transformers model. The default MiniLM revision is pinned. Models cache under `.neuroroute/hf-cache/hub`. After the artifacts are cached, set `NEUROROUTE_EMBEDDING_OFFLINE=true` and `NEUROROUTE_LOCAL_MODEL_OFFLINE=true` for offline use. Launch the app from the project root or set an absolute `NEUROROUTE_MODEL_CACHE` path. Optional web search uses `NEUROROUTE_BRAVE_API_KEY`.

Provider and checkpoint references are available for [Chat Completions](https://developers.openai.com/api/reference/resources/chat), [Brave Web Search](https://api-dashboard.search.brave.com/documentation/services/web-search), [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), and [SmolLM2 360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).

For hosted cost estimates, configure both input and output prices for each model in USD per million tokens. Use prices for the selected provider and model. Cost remains unavailable when prices are missing. Local CPU and mock runs have no API usage charge figure. CPU time and electricity are outside the estimator.

## Try the pathways

| Pathway | Playground example |
| --- | --- |
| Fast | `What is the capital of Japan?` |
| Reasoning | `Compare FIFO and LIFO for an undo feature.` |
| Retrieval | Upload a TXT file containing `Atlas launches on September 9.` and ask for the Atlas launch date. |
| Tool | `Calculate (12 + 5) * 2` or `Run Python expression: sum([4, 8, 12])`. |
| Verified | `Independently verify whether all prime numbers greater than 2 are odd.` |

The restricted Python tool supports arithmetic and bounded `sum`, `min`, `max`, and `len` over literal sequences. It interprets approved syntax directly, with limits on input length, tree size, numeric magnitude, and exponent size. Uploaded PDF, TXT, and Markdown files are limited to 10 MB each. PDFs need extractable text. Trace and document records live in `.neuroroute/neuroroute.sqlite3`. That database contains prompts, answers, and retrieved excerpts, and is shared by sessions using the same data directory.

Try a deterministic selection query with `Pick exactly two different items to maximize value under a total weight limit of 7. A has weight 4 and value 8, B has weight 3 and value 6, C has weight 2 and value 5, and D has weight 5 and value 9. Explain ties.` The adaptive tool returns both optimal pairs, each worth 14. Document answers use short source labels during generation. Adaptive routing can try one citation repair before a full rewrite.

## Demo a routing decision

1. Select `local` in Settings. In Playground, click **Load selection puzzle** and **Execute request** without attachments.
2. Click **Replay with fixed baseline**. The two cards show the actual answers, model calls, elapsed time, and routing decisions. Expand **Recorded steps** to see the solver output. The comparison uses the last submitted query and its attachments under the same settings.
3. Edit the weight limit from `7` to `6` and execute again. The adaptive solver will choose A + C with a maximum value of 13. Replay this version to compare the edited case.

Elapsed time in this one-off comparison can include the first model load. Benchmark Arena reports results across repeated queries.

## Reproduce the benchmark

Run Benchmark Arena or use the CLI. This command uses the cached CPU models, a fixed 96-token generation ceiling, and three repetitions per case and mode.

```powershell
$env:NEUROROUTE_PROVIDER = 'local'
$env:NEUROROUTE_EMBEDDING_OFFLINE = 'true'
$env:NEUROROUTE_LOCAL_MODEL_OFFLINE = 'true'
$env:NEUROROUTE_BUDGET_OUTPUT_TOKENS = '96'
.\.venv\Scripts\python.exe -m neuroroute.benchmark --repetitions 3 --output local-results.json
```

For the first download, leave the offline flags unset. Both modes see the same prompt and selected documents. The baseline always uses the capable model and a fixed output ceiling. Adaptive mode can use direct tools, a smaller model, or verification, and can lower its output ceiling. The benchmark alternates mode order, keeps failures in the denominators, and stores raw traces and model revisions. Model weights are loaded before the timed comparison in local mode. Document ingestion also precedes timed requests. Benchmark quality uses numeric checks, citation checks, and explicit phrase criteria. Phrase checks are a reproducible proxy for subjective correctness.

## Measured results

The refined local CPU comparison used seven cases, three repetitions per mode, and rubric version 1.0.1.

| Metric | Fixed baseline | Adaptive |
| --- | ---: | ---: |
| Task success | 12/21 (57.1%) | 21/21 (100%) |
| Mean rubric quality | 64.3% | 100% |
| Mean latency | 7.29 s | 4.23 s |
| Median latency | 6.15 s | 1.23 s |
| Model calls | 21 | 12 |
| Escalation rate | 0.0% | 0.0% |
| Estimated cost | Unavailable | Unavailable |

Adaptive solved the selection puzzle in about 15 ms with zero model calls. Its three document trials each returned the requested date with a valid source citation, using one model call and no escalations. Document latency averaged 6.22 s for adaptive and 5.48 s for baseline. These results describe seven test cases running on one CPU host with the pinned local models. Hosted API latency and cost remain unmeasured. [Benchmark data and traces](data/benchmarks/local-cpu-refined.json)

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error
.\.venv\Scripts\python.exe -m pip check
```

See [the architecture](docs/architecture.md) and [development plan](plan.md) for coverage and open acceptance items.
