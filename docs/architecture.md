# NeuroRoute Architecture

The core package is independent of Streamlit. A request produces a structured classification and an explainable route. The executor runs a bounded sequence of model and tool calls, evaluates the result, and records each step in a local SQLite trace. Bounded escalation can address a specific evaluation failure. The fixed baseline uses a single configured model and shares the adaptive pipeline's benchmark dataset and scoring rules.

## Boundaries

| Component | Responsibility |
| --- | --- |
| Configuration and model registry | Validate limits and model metadata, resolve providers, and read credentials from the environment. |
| Classifier and routing policy | Extract request features, identify required capabilities, and rank eligible models for a route. |
| Executor and evaluator | Enforce limits, dispatch authorized steps, evaluate quality signals, and return an explicit terminal status. |
| Retrieval and tools | Retrieve scoped evidence and perform typed, bounded operations. The Python demonstration uses a restricted expression interpreter. |
| Persistence | Store requests and ordered trace events in SQLite. Store retrieved chunks with their vector index. |
| Streamlit and benchmark runner | Call the core service, inspect recorded executions, and compare fixed and adaptive runs. |

The five adaptive pathways are fast, reasoning, retrieval, tool execution, and verified. Verification, retrieval, or tools can be included when multiple requirements apply. An arithmetic request on the tool pathway can finish with zero model calls. The baseline uses its fixed capable model and receives the same uploaded document excerpts when applicable.

## Runtime behavior

- The provider registry exposes deterministic mock text, a local CPU adapter for pinned default SmolLM2 weights, and an OpenAI-compatible HTTP adapter. All use the same interface. Only locally configured model IDs or trusted environment settings select provider artifacts and endpoints.
- Model calls reserve estimated input and maximum output tokens before work. Returned usage replaces estimates where supplied. Unknown prices block priced calls when a cost cap is enabled. A remote service may still bill usage after a local timeout, and provider tokenization can differ from the reservation estimate.
- Document text is cleaned, chunked, embedded, and indexed per document. SQLite commits serialized FAISS data and its corresponding source mapping together. Search is scoped to the document IDs included in the request. Embeddings and the index are local. Selected excerpts are sent to the configured answer and verification models when those models run remotely.
- The executor writes running and terminal event states. Retrying a transient provider failure consumes a model call and an explicit retry allowance. Escalation follows a separate allowance. An asyncio deadline stops the pipeline. Synchronous document work already running in a worker thread can finish in the background, and local model generation checks the deadline between tokens.
- Evaluation reports a heuristic quality signal, known-source citation coverage, and a separate verifier verdict. Citation checks confirm references resolve. Independent verification can assess whether a claim follows from the cited evidence.
- Answer models see short per-request citation labels such as `[D1]`. The executor resolves them to stable source IDs before evaluation and storage. Adaptive mode can cite a verbatim draft, quote a unique source sentence confirming a simple requested date, or make one short model call to identify supporting excerpts. The repair uses the normal execution budget and preserves independent verification on verified routes.
- The selection tool handles explicit exact-cardinality, integer weight and value prompts with one weight limit. It enumerates at most 10,000 combinations and reports the maximum value, tied selections, or infeasibility. The same tool is available with local and hosted providers.
- Mock and live results retain distinct provider labels. Local model timing is measured on the host. Local compute cost is unavailable. Model downloads and first-load warmup are outside benchmark request latency.

See [the development plan](../plan.md) for verified implementation status.
