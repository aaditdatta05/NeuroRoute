# NeuroRoute Development Plan

## Current Progress

- **Current phase** — Phase 11, hackathon replay delivered
- **Current task** — Playground replay ready for the demo
- **Completed tasks** — 38
- **Remaining tasks** — 0
- **Overall progress** — 38 of 38 (100%)
- **Last updated** — 2026-12-05

## Project Objective

Build an adaptive AI execution engine that selects a model, tools, and verification steps for each request. Compare it with a fixed-model pipeline on the same dataset and report measured quality, latency, and estimated cost. Prioritize real provider execution and reproducible evaluation for the hackathon demo.

## Repository Inspection

The NeuroRoute workspace contained no files, Git metadata, or existing implementation at inspection. There are no dependency manifests, tests, documentation, or services to reuse. Python 3.12.9 is the `python` command, and the Windows launcher lists Python 3.12 and 3.13. Git is installed. Dependency installation, provider access, and pricing configuration remain to be verified.

## Architecture

- **Core package.** Keep the classifier, routing policy, model registry, executor, evaluation, budgets, retrieval, tools, trace storage, and benchmarking in a Python package. Use shared Pydantic schemas for requests, classifications, route decisions, events, and results. Start with Python 3.12 and verify the dependencies in a clean virtual environment.
- **Classification and routing.** Combine request structure, constraint count, attachment context, expression detection, and domain signals. Emit named capabilities, complexity, risk, estimated tokens, context needs, budget tier, and routing confidence as a heuristic indicator. A policy table defines route requirements. Filter model candidates for capabilities, availability, context, and budget, then rank eligible candidates by route suitability, estimated cost, and latency. Record the decision and its rationale.
- **Execution.** A bounded async runner executes the selected pathway and records timed events. Use fast generation for simple requests, capable generation and evaluation for reasoning, evidence retrieval and citation checks for document questions, typed tool execution and validation for tool tasks, and an independent verifier for difficult or high-risk requests. Route plans can combine required steps. Permit a bounded escalation when another pathway can address a recorded failure. Expose a synchronous entry point for Streamlit.
- **Providers and budgets.** The registry supports an OpenAI-compatible adapter, a deterministic mock adapter, and a local CPU adapter that enables real testing without hosted credentials. Store model capabilities, modalities, context limits, pricing, and availability in the registry. Read credentials from the environment. Reserve against configured token ceilings and known pricing before calls, then reconcile with returned usage. Record estimate provenance, deadlines, retry counts, and escalation counts. Treat unknown prices as unknown and make their handling explicit when a cost cap is active.
- **Retrieval and tools.** Parse PDF, TXT, and Markdown uploads, then clean and chunk text with source and page metadata. Use Sentence Transformers and FAISS for semantic search, with a relevance threshold, bounded context, and stable citation IDs. Store chunk metadata and index versions together. Register typed tools for arithmetic, document retrieval, a restricted Python demonstration, and optional read-only web search. Use an allowlisted interpreter for the demonstration. It evaluates bounded Python expressions with explicit input and resource limits, without host code execution.
- **Evaluation.** Combine deterministic checks, tool success, evidence coverage, citation validity, and structured verifier agreement where applicable. Track routing confidence, answer confidence, evidence coverage, verification result, and evaluation status separately. Label confidence as a heuristic. Return uncertainty, timeout, cancellation, or failure explicitly when applicable.
- **Persistence and UI.** Use SQLite and SQLAlchemy for requests, ordered events, and benchmark runs. Build Streamlit pages for Overview, Playground, Execution Graph, Routing Analytics, Benchmark Arena, and Settings. Use Plotly for persisted metrics and Graphviz for actual execution events. Store model and policy settings independently of credentials.
- **Benchmark.** Run a versioned dataset through one fixed capable model and the adaptive executor. Give both modes the same source materials and apply the same scoring rules. Record configurations, run order, failures, repetitions, per-case outcomes, and latency and cost summaries. Report quality alongside cost and latency, with mock and live results kept separate.

## Technical Risks

| Risk | Planned check or mitigation |
| --- | --- |
| Windows dependency compatibility and initial embedding download | Verify wheel installation and PDF-to-search smoke tests before relying on the retrieval stack. Document the embedding model and offline setup. |
| Provider availability, pricing, and variable outputs | Verify a real request as soon as credentials are available. Record model IDs, prices, usage provenance, failures, and repeat counts in benchmark exports. |
| Quota, cancellation, and retries | Enforce limits before each call, propagate deadlines into provider requests, and test failures and cancellation with a fake adapter. A remote request may incur usage even after local cancellation. |
| Untrusted prompts, documents, and tool results | Treat retrieved content as data. Use typed, allowlisted operations, limit upload sizes and tool inputs, and test attempts to run imports, access files, or read credentials. |
| Evidence quality and misleading benchmark gains | Test irrelevant and missing evidence, use deterministic ground truth where possible, apply identical scoring, and retain failures in aggregates. |
| SQLite concurrency and index consistency | Use short transactions and test concurrent trace writes and recovery from interrupted index updates. |
| Sensitive trace content | Persist inputs and outputs locally as requested, redact known credentials, and document what is stored and where. |

## Development Phases

### Phase 0 · Repository Inspection & Foundation

- [x] Inspect repository, documentation, dependencies, and reusable functionality. **Verified** with the workspace listing, file search, and Git status.
- [x] Establish the initial plan, architecture proposal, and acceptance criteria. **Verified** against the development brief and task counts below.
- [x] Approve the proposed architecture. **Verified** The user replied `continue` after reviewing the proposal.
- [x] Scaffold the Python package and test environment. **Verified** Editable install, core imports, and `pip check` succeeded in the Python 3.12 virtual environment. Added the architecture document.

### Phase 1 · Core Infrastructure

- [x] Define shared Pydantic schemas and configuration. **Verified** 8 tests passed with warnings treated as errors, including request validation, invalid limits, trace round-trip, and secret exclusion.
- [x] Implement the model registry and provider adapters. **Verified** Deterministic mock, hosted-compatible transport, and real local CPU generation verified, including actual local input and output token usage.
- [x] Implement SQLite persistence. **Verified** A concurrent 16-request test verified atomic writes, ordered event reconstruction, event updates, and reopen behavior.

### Phase 2 · Classification & Routing

- [x] Implement structured task classification, complexity, and risk assessment. **Verified** 7 fixtures passed for general, arithmetic, coding, research, document, tool, and combined risk and complexity cases.
- [x] Implement a policy-driven router with explanations. **Verified** All 7 route tests passed, including five pathways and context, availability, and cost constraints.

### Phase 3 · Execution Engine

- [x] Implement the event-producing executor with fast and reasoning pathways. **Verified** Both paths executed via the same service and persisted their model, evaluation, and terminal trace.
- [x] Implement retrieval, tool, and verified pathways. **Verified** Integration tests exercised ordered model and tool events, citations, verified escalation, and bounded failure.
- [x] Implement cancellation and terminal failure handling. **Verified** Deadline and external cancellation fixtures persisted terminal status and stopped further stages.

### Phase 4 · Retrieval & Tools

- [x] Implement document ingestion and configurable chunking. **Verified** Verified TXT, Markdown, and a generated text PDF, plus malformed input and chunk size limits.
- [x] Implement embedding, FAISS persistence, and evidence assembly. **Verified** Actual Sentence Transformers generated 384-dimensional vectors. FAISS ranked the Atlas document first (0.866) and omitted unrelated music content at the configured threshold.
- [x] Implement the typed tool registry, calculator, retrieval tool, and restricted Python demonstration. **Verified** Calculator and restricted interpreter tests passed, and the retrieval route invoked the registered document tool with selected IDs.
- [x] Implement the optional web search adapter. **Verified** Brave transport tests verified credentials are supplied via a header, snippets are attributed, malformed URL schemes are filtered, and timeout and HTTP failure are recorded. Live search requires a Brave key.

### Phase 5 · Evaluation, Escalation & Budgets

- [x] Implement evaluation and independent verification. **Verified** Numeric equality, citations, failed tools, disagreement, and separate verifier calls were exercised with deterministic fixtures.
- [x] Implement latency, model-call, and cost accounting and limits. **Verified** Reservation, unknown prices, measured latency, deadline propagation, and provider usage reconciliation were tested.
- [x] Implement bounded escalation and uncertainty handling. **Verified** A scripted case recovered after escalation and a call-limit fixture terminated as uncertain.

### Phase 6 · Observability

- [x] Persist full traces and derive analytics from stored records. **Verified** SQLite and UI fixtures verified ordered reconstruction, model counts, and dashboard aggregates.
- [x] Generate inspectable graph data from trace events. **Verified** Graphviz and node inspection use recorded events and status colors. The UI test checks node count.

### Phase 7 · Streamlit Frontend

- [x] Build the multipage shell and Playground. **Verified** AppTest navigated to Playground and executed adaptive and baseline requests.
- [x] Build Overview and Routing Analytics. **Verified** AppTest verified empty states, persisted request counts, and analytics.
- [x] Build Execution Graph and Settings. **Verified** AppTest opened both pages, matched nodes to events, and applied a validated threshold.
- [x] Build Benchmark Arena. **Verified** AppTest ran and persisted a comparison and rendered history and export controls.

### Phase 8 · Benchmarking

- [x] Build and version the benchmark cases and scoring rubric. **Verified** Dataset v1.0.0 covers seven categories with references, capabilities, fixed rubric checks, and explicit evidence criteria.
- [x] Implement fixed baseline, paired runs, persistence, and export. **Verified** Paired-run tests verified shared inputs, alternating order, fixed model, mock cost handling, and persisted JSON round-trip.
- [x] Run and validate comparisons. **Verified** Verified 14 mock traces and 42 real local CPU traces across matched pairs. Adaptive rubric quality was 78.6% versus 50.0%, success 71.4% versus 42.9%, and mean latency 9.29 s versus 7.39 s. Local compute cost was unavailable.

### Phase 9 · Integration & Delivery

- [x] Run backend and Streamlit tests in a clean environment. **Verified** All 48 tests passed with warnings treated as errors in the project venv, and the Streamlit health endpoint and six HTTP routes returned 200.
- [x] Verify the live end-to-end demo. **Verified** AppTest submitted five actual local routes through the Streamlit Playground, including a real document upload. It then opened the event graph and confirmed the persisted live benchmark in the arena.
- [x] Complete README, architecture documentation, and demo scenarios. **Verified** Reviewed setup commands against the installed environment and running server, and linked raw results and documented limits and reproduction.
- [x] Review the brief's definition of done and reconcile this plan. **Verified** Recorded the acceptance evidence and open issues above. The final full test suite passed 51 tests with warnings as errors, and pip reported no broken requirements.

### Phase 10 · Routing and Evaluation Refinements

- [x] Accept worked numeric answers in the benchmark grader. The recorded `17 * 2 = 34` example now passes and incorrect or ambiguous examples fail.
- [x] Verify short source labels and a bounded citation repair step. Retrieval tests cover stable ID resolution, valid repair, unknown labels, and insufficient evidence.
- [x] Verify deterministic optimization for small exact-cardinality selection queries. Tests cover ties, infeasibility, unsupported constraints, the search bound, and a zero-call benchmark route.
- [x] Run and document a new paired local comparison using rubric version 1.0.1. Verified 42 matched runs, recomputed metrics, and confirmed the one-call citation and zero-call solver paths.

### Phase 11 · Hackathon Replay

- [x] Add Playground replay with the recorded query and attachments, paired results, and an editable selection example. AppTest covered document reuse, paired model-call counts, rerun behavior, and a modified weight limit.
- [x] Verify the running app with the real local provider and document the demo. The live Streamlit agent API confirmed both comparison cards and the stored query pair with zero adaptive and one baseline model call. All 64 tests passed.

Each completed task gets a checklist update, a test result, and the next task before dependent work proceeds. On resumption, read this plan, inspect the workspace, and verify the last completed task against the development log.

## Definition of Done Evidence

| Requirement | Evidence |
| --- | --- |
| App startup and interactive requests | Streamlit health and all six page endpoints returned HTTP 200. AppTest exercised navigation, both execution modes, uploads, settings, and benchmark controls. |
| Structured classification, routing, and distinct execution components | Pydantic schemas and focused policy fixtures cover all five routes. Local execution exercised actual language model inference, CPU arithmetic, and Sentence Transformers with FAISS. |
| Configurable providers and guarded tools | Registry and transport tests cover deterministic mock mode, local inference, and the hosted-compatible adapter. Input checks and interpreter tests reject filesystem, import, and unsupported expression operations. |
| Evaluation, escalation, termination, budgets, and usage | Integration tests cover disagreement, insufficient evidence, transient retry, a successful escalation, exhausted budgets, cancellation, provider usage, and terminal events. |
| Persistent trace, graph, and dashboard | Tests reconstruct ordered SQLite events after reopening, compare graph node counts with actual events, and check dashboard counts against stored traces. |
| Fixed and adaptive benchmarking | The same seven versioned cases ran in both modes with alternating order and shared scoring. Raw mock and local results record per-case traces, settings, and runtime versions. |
| Setup and progress documentation | README, architecture notes, environment template, requirements, and this checked development plan accompany the app. |

## Open Issues

- Hosted generation and Brave search passed transport tests. Live operation requires the respective credentials and hosted cost estimates require model pricing.
- The refined local comparison improved rubric quality, success, and aggregate latency. The document route passed all three adaptive trials with citations and averaged 6.22 s versus 5.48 s for baseline. The refinement has been measured on seven cases with pinned local models.
- The CPU comparison reports latency, token usage, and quality. Local compute cost was unavailable.

## Development Log

### 2026-12-02

- **Completed** — Inspected the workspace and prepared the architecture proposal and development plan.
- **Files changed** — `plan.md`.
- **Tests executed** — Workspace listing and file search, Git status, Python and Git version checks, and plan checklist validation.
- **Test results** — Workspace was empty and had no Git metadata. Python 3.12.9 and Git 2.53.0 were available. There is no application test suite yet.
- **Issues identified** — Dependency compatibility and live provider execution are unverified.
- **Next task** — After architecture approval, scaffold the Python package and verify dependency installation and imports in a clean Python 3.12 environment.

### 2026-12-02 · Foundation

- **Completed** — Recorded architecture approval and created the project scaffold.
- **Files changed** — `plan.md`, `pyproject.toml`, `.gitignore`, `neuroroute/__init__.py`, `docs/architecture.md`.
- **Tests executed** — Created a virtual environment with `python -m venv .venv` and attempted an editable install with the test extra.
- **Test results** — Virtual environment creation succeeded. The default sandbox blocked the package download with Windows socket error 10013.
- **Next task** — Verify the editable install and imports after the install request resolves.

### 2026-12-03 · Environment verified

- **Completed** — Verified the scaffold and dependency installation.
- **Tests executed** — Editable install, core import smoke test, and `pip check`.
- **Test results** — The escalated dependency install succeeded. All imports passed and pip reported no broken requirements.
- **Next task** — Fix a URL default serialization warning and rerun the schema tests.

### 2026-12-03 · Shared schemas and settings

- **Completed** — Added typed request, trace, and budget data with environment-based configuration.
- **Files changed** — `neuroroute/schemas.py`, `neuroroute/config.py`, `.env.example`, `tests/test_config.py`.
- **Test results** — All 8 configuration tests passed with warnings treated as errors.
- **Next task** — Test the provider adapter and model registry.

### 2026-12-03 · Model registry and provider adapters

- **Implemented** — Model metadata, deterministic mock mode, and an async OpenAI-compatible adapter with usage and sanitized errors.
- **Files changed** — `neuroroute/providers.py`, `tests/test_providers.py`.
- **Test results** — All 3 provider tests passed. HTTP transport tests covered usage and failures. No provider credential was found in the environment, so live acceptance remains open.
- **Next task** — Implement SQLite trace persistence. This work can proceed independently of provider credentials.

### 2026-12-03 · SQLite persistence

- **Completed** — Implemented request and ordered-event persistence using SQLAlchemy and SQLite.
- **Files changed** — `neuroroute/storage.py`, `tests/test_storage.py`.
- **Test results** — Concurrent writes, event update, ordering, and reopen checks passed.
- **Next task** — Implement and test structured classification.

### 2026-12-03 · Structured classification

- **Completed** — Added classification using request shape, attachments, expression detection, and vocabulary signals.
- **Files changed** — `neuroroute/classifier.py`, `tests/test_classifier.py`.
- **Test results** — All 7 classification fixtures passed.
- **Next task** — Route classifications through a policy table and test constraints.

### 2026-12-03 · Routing policy

- **Completed** — Added pathway policies, model eligibility checks, ranking, and recorded reasons.
- **Files changed** — `neuroroute/router.py`, `tests/test_router.py`.
- **Test results** — All 7 routing tests passed.
- **Next task** — Connect route decisions to a bounded executor, evaluation, and tools.

### 2026-12-03 · Tool and evaluation foundations

- **Implemented** — Bounded calculator and Python expression interpreter, typed tool results, numeric validation, citation checks, and verifier agreement handling.
- **Files changed** — `neuroroute/tools.py`, `neuroroute/evaluation.py`, `tests/test_evaluation.py`.
- **Test results** — All 9 tests passed. Registry retrieval and executor-driven model verification are still open.
- **Next task** — Enforce budget reservations and connect the executor.

### 2026-12-03 · Bounded executor

- **Completed** — Connected fast and reasoning generation, direct arithmetic, independent verification, escalation, limits, cancellation, and terminal trace persistence.
- **Files changed** — `neuroroute/executor.py`, `neuroroute/budget.py`, `tests/test_executor.py`.
- **Test results** — All 8 executor tests passed. Retrieval is pending and live model measurements still require credentials.
- **Next task** — Verify document ingestion and semantic search, then integrate the retrieval route.

### 2026-12-03 · Retrieval, tools, and pathway integration

- **Completed** — Added document ingestion and chunking, FAISS persistence, document retrieval registration, and the optional Brave adapter.
- **Files changed** — `neuroroute/retrieval.py`, `neuroroute/websearch.py`, `neuroroute/service.py`, `neuroroute/config.py`, `neuroroute/router.py`, `neuroroute/executor.py`, `.env.example`, and retrieval and search tests.
- **Test results** — Initial PDF fixture lacked a font resource. Corrected the fixture and the full suite passed. FAISS persistence and relevance filtering were verified with a deterministic encoder. A real Sentence Transformers model download and smoke test remains open. Brave transport and failure handling passed, and a live Brave key has not been configured.
- **Next task** — Exercise paired benchmarks and verify the production embedding backend.

### 2026-12-03 · Paired benchmark

- **Completed** — Added versioned cases, shared scoring, alternating run order, trace-level raw output, persisted run history, and a CLI export.
- **Files changed** — `neuroroute/benchmark.py`, `neuroroute/benchmark_cases.py`, `tests/test_benchmark.py`.
- **Test results** — Paired runs across two repetitions passed all harness assertions. Mock runs demonstrate harness behavior. Live comparison is pending credentials.
- **Next task** — Build the Streamlit application.

### 2026-12-03 · Streamlit and production retrieval

- **Completed** — Wired all six pages to persisted records, checked server startup and HTTP routes, and verified the real embedding backend.
- **Files changed** — `app.py`, `pages/`, `.streamlit/config.toml`, `neuroroute/ui.py`, `neuroroute/analytics.py`, `neuroroute/storage.py`, `neuroroute/retrieval.py`, and `tests/test_ui.py`.
- **Test results** — All 48 tests passed with warnings treated as errors. AppTest found a deadline input type mismatch and a settings form key collision, both corrected. The semantic smoke retrieved the Atlas document (0.866) and filtered the unrelated sample.
- **Next task** — Execute the comparison with real local language models and record the trade-offs.

### 2026-12-03 · Real local generation

- **Completed** — Added a local CPU provider and pinned its two default SmolLM2 revisions. Added a bounded transient retry policy and removed the model dependency for direct arithmetic.
- **Files changed** — `neuroroute/local_provider.py`, provider, routing, budget settings, executor, UI, and tests.
- **Test results** — Verified both checkpoint loads and inspected real, non-estimated usage from completed local model requests. The hosted-compatible adapter passed transport-level tests and no hosted credentials were configured.
- **Next task** — Finish the real paired benchmark and check the live UI.

### 2026-12-03 · Optional search adapter

- **Completed** — Verified the Brave search adapter against a controlled transport for citation normalization, timeouts, and HTTP failures.
- **Files changed** — `tests/test_websearch.py`.
- **Test results** — Search adapter test passed. No Brave credential was configured for a live request.
- **Next task** — Validate the real local benchmark and UI.

### 2026-12-03 · Measured benchmark

- **Completed** — Ran the mock harness once and local CPU inference three times per case and mode. Independently validated paired inputs and recomputed metrics from raw results.
- **Files changed** — `data/benchmarks/mock-smoke.json`, `data/benchmarks/local-cpu.json`.
- **Test results** — Local adaptive improved rubric quality and task success, with higher average and median latency. No cost estimate was available. Mock and local metrics are labeled separately.
- **Next task** — Verify the local Streamlit flow and reconcile the delivery checklist.

### 2026-12-03 · Delivery verification

- **Completed** — Exercised all five pathways through the Streamlit UI with real CPU models, calculation, and an uploaded document. Opened the execution graph and confirmed the persisted local comparison in Benchmark Arena. Finished setup, measured findings, and reproducibility documentation.
- **Files changed** — `README.md`, `requirements.txt`, `docs/architecture.md`, `plan.md`, and the exported benchmark results.
- **Tests executed** — Full Pytest suite with warnings as errors, pip dependency consistency, and live local Streamlit AppTest smoke.
- **Test results** — 51 tests passed. `pip check` reported no broken requirements. The live UI recorded real fast, reasoning, tool, retrieval, and verification events, including uncertain outcomes when the verifier or citations were insufficient.
- **Open issues** — Measured local latency trade-off, weak full-pass accuracy on the document and complex cases, and unavailable hosted and Brave credentials.
- **Next task** — When hosted credentials and model pricing are available, repeat the paired benchmark and inspect the document and verification cases.

### 2026-12-05 · Routing and evaluation refinements

- **Completed** — Updated the numeric rubric, added bounded citation repair and a deterministic exact-cardinality selection solver, then reran both modes with the pinned local models.
- **Tests executed** — Full Pytest with warnings as errors and independent assertions on the 42 paired traces. Hosted citation repair was verified through mocked HTTP with usage reconciliation.
- **Test results** — 63 tests passed. The real adaptive run passed 21/21 trials against 12/21 for baseline, used 12 versus 21 model calls, and averaged 4.23 s versus 7.29 s. The three adaptive document trials were cited with one call each. The three selection trials required zero calls.
- **Files changed** — Evaluation, execution, routing and tools, regression tests, architecture and README, and the refined benchmark export.
- **Open issues** — No live hosted credentials or pricing were used. Results cover seven local benchmark cases.

### 2026-12-05 · Hackathon Playground replay

- **Completed** — Added an editable selection puzzle and same-query comparison with actual answers, routing rationale, elapsed time, model calls, and recorded steps.
- **Files changed** — `neuroroute/ui.py`, `neuroroute/benchmark_cases.py`, `tests/test_ui.py`, `README.md`, and `plan.md`.
- **Tests executed** — Full Pytest with warnings as errors and a running Streamlit Agent API check with the local provider.
- **Test results** — 64 passed. The live puzzle showed both optimal pairs and stored zero adaptive versus one baseline model call. AppTest verified attachment reuse, no extra execution on rerun, and a different answer after reducing the weight limit.
