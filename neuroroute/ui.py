import plotly.express as px
import streamlit as st
from graphviz import Digraph, escape
from pydantic import ValidationError

from neuroroute.analytics import by_path, mean, summarize
from neuroroute.benchmark import BenchmarkRun, relative_gain, run_benchmark
from neuroroute.benchmark_cases import SELECTION_PROMPT
from neuroroute.config import BudgetLimits, Settings
from neuroroute.providers import ProviderError
from neuroroute.schemas import Mode, Request, Status, Trace
from neuroroute.service import NeuroRoute
from neuroroute.tools import ToolError


def fmt(value: float | None, pattern: str) -> str:
    return 'Unavailable' if value is None else format(value, pattern)


def metrics(columns, entries):
    for column, (label, value) in zip(columns, entries, strict=True):
        column.metric(label, value)


def trace_rows(traces):
    return [{
        'Request': trace.request.prompt[:110], 'Status': trace.status.value,
        'Pathway': trace.routes[0].pathway.value if trace.routes else 'unrouted',
        'Latency (ms)': round(trace.latency_ms, 1), 'Est. cost (USD)': trace.usage.estimated_cost,
        'Time (UTC)': trace.created_at.strftime('%Y-%m-%d %H:%M:%S'),
    } for trace in traces]


def active_traces(service, settings):
    return [trace for trace in service.store.recent() if trace.provider == settings.provider]


def bar(labels, values, x, y):
    if not labels:
        st.info('No data recorded.')
        return
    fig = px.bar(x=labels, y=values, labels={'x': x, 'y': y})
    fig.update_traces(marker_color='#54d6ba')
    fig.update_layout(height=280, margin=dict(t=20, r=10, b=20, l=10), paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig)


def overview(service: NeuroRoute, settings: Settings):
    st.title('Overview')
    traces = active_traces(service, settings)
    if not traces:
        st.info('No requests recorded for this provider. Submit a request in Playground to populate the dashboard.')
        return
    summary = summarize(traces)
    metrics(st.columns(5), [
        ('Requests processed', str(summary.count)),
        ('Average latency (ms)', fmt(summary.latency_ms, ',.1f')),
        ('Estimated cost (USD)', fmt(summary.cost, ',.6f')),
        ('Average quality signal', fmt(summary.quality, '.0%')),
        ('Escalation rate', fmt(summary.escalation_rate, '.0%')),
    ])
    left, right = st.columns(2)
    with left:
        st.subheader('Routing distribution')
        routes = by_path(traces)
        bar(list(routes), [len(group) for group in routes.values()], 'Initial pathway', 'Requests')
    with right:
        st.subheader('Model usage')
        usage = service.store.model_usage(settings.provider)
        bar(list(usage), list(usage.values()), 'Model', 'Completed calls')
    st.subheader('Recent activity')
    st.dataframe(trace_rows(traces[:20]), hide_index=True)


def playground(service: NeuroRoute, settings: Settings):
    st.title('Playground')
    if settings.provider == 'mock':
        st.info('Deterministic mock mode. Generic model text is a fixture. Calculator and document operations run locally.')
    with st.form('request'):
        prompt = st.text_area('Request', key='playground_prompt', height=135, max_chars=24000,
                              placeholder='Calculate (12 + 5) * 2')
        files = st.file_uploader('Supporting documents', type=['txt', 'md', 'pdf'], accept_multiple_files=True)
        mode = st.radio('Execution mode', list(Mode), key='playground_mode', horizontal=True,
                        format_func=lambda item: item.value.title())
        submitted = st.form_submit_button('Execute request', type='primary')
    st.button('Load selection puzzle', key='load_selection_puzzle', on_click=load_selection_puzzle)
    if submitted:
        if not prompt.strip() or len(files) > 20:
            st.error('Enter a request and attach at most 20 documents.')
        else:
            try:
                with st.spinner('Preparing inputs and running NeuroRoute…'):
                    documents = tuple(service.documents.ingest(file.name, file.getvalue()) for file in files)
                    request = Request(prompt=prompt, mode=mode, documents=documents)
                    trace = service.executor.run(request)
                st.session_state['last_trace'] = trace.id
                st.session_state['playground_replay_input'] = (trace.id, request, settings)
                st.session_state.pop('playground_replay_trace', None)
            except ToolError as exc:
                st.error(str(exc))
    last = st.session_state.get('last_trace')
    if last and (trace := service.store.get(last)):
        show_replay(service, settings, trace)


def load_selection_puzzle():
    st.session_state['playground_prompt'] = SELECTION_PROMPT
    st.session_state['playground_mode'] = Mode.ADAPTIVE


def show_replay(service: NeuroRoute, settings: Settings, original: Trace):
    saved = st.session_state.get('playground_replay_input')
    if not saved or saved[0] != original.id:
        show_result(original)
        return
    _, request, original_settings = saved
    alternate_mode = Mode.BASELINE if request.mode == Mode.ADAPTIVE else Mode.ADAPTIVE
    st.subheader('Why this route?')
    st.caption(f'Replay the last executed query with the same attachments and provider settings · {original.provider}')
    replay_id = st.session_state.get('playground_replay_trace')
    replay = service.store.get(replay_id) if replay_id else None
    if replay:
        adaptive, baseline = (original, replay) if request.mode == Mode.ADAPTIVE else (replay, original)
        st.caption('One run per mode. Elapsed time can include the first model load.')
        with st.expander('Compared query'):
            st.text(original.request.prompt)
            st.caption(f'{len(original.request.documents)} attached document(s)')
        left, right = st.columns(2, border=True)
        with left:
            replay_card('Adaptive', adaptive)
        with right:
            replay_card('Fixed baseline', baseline)
        return

    same_settings = settings == original_settings
    if not same_settings:
        st.info('Execute the query again to compare both runs under your current settings.')
    label = 'Replay with fixed baseline' if alternate_mode == Mode.BASELINE else 'Replay with adaptive routing'
    if st.button(label, key='replay_alternate_route', disabled=not same_settings) and same_settings:
        with st.spinner('Executing the same request in the other mode…'):
            replay = service.executor.run(request.model_copy(update={'mode': alternate_mode}))
        st.session_state['playground_replay_trace'] = replay.id
        st.rerun()
    show_result(original)


def replay_card(label: str, trace: Trace):
    st.markdown(f'**{label}**')
    metrics(st.columns(2), [
        ('Elapsed time', f'{trace.latency_ms:,.1f} ms'),
        ('Model calls', str(trace.usage.model_calls)),
    ])
    st.caption(f'Execution status · {trace.status.value.replace("_", " ").capitalize()}')
    for route in trace.routes:
        st.markdown(f'**{route.pathway.value.title()}** · {route.explanation}')
    if trace.error:
        st.error(trace.error)
    st.markdown(trace.answer or 'This execution returned no answer.')
    if assessment := trace.assessment:
        st.caption(f'Quality signal · {assessment.answer_confidence:.0%} · {assessment.status.value.capitalize()}')
        for finding in assessment.findings:
            st.write(finding)
        if assessment.verification is not None:
            st.write('Verifier confirmed the answer.' if assessment.verification else 'Verifier did not confirm the answer.')
    show_sources(trace)
    if trace.events:
        with st.expander('Recorded steps'):
            for event in trace.events:
                st.text(f'{event.component} · {event.status.value} · {event.duration_ms:,.1f} ms')
                if event.error:
                    st.write(event.error)
                elif event.status != Status.RUNNING and event.component.startswith('Tool') and event.output_summary:
                    st.write(event.output_summary)


def show_result(trace: Trace):
    st.subheader('Result')
    if trace.status != Status.COMPLETED:
        st.warning(f'Execution ended with status {trace.status.value.replace("_", " ")}.')
    if trace.error:
        st.error(trace.error)
    if trace.answer:
        st.markdown(trace.answer)
    latest = trace.routes[-1] if trace.routes else None
    if latest:
        st.subheader(latest.pathway.value.title() + ' pathway')
        st.write(latest.explanation)
    st.caption(f'Provider mode · {trace.provider}')
    assessment = trace.assessment
    metrics(st.columns(4), [
        ('Latency (ms)', fmt(trace.latency_ms, ',.1f')),
        ('Est. cost (USD)', fmt(trace.usage.estimated_cost if trace.provider != 'mock' else None, '.6f')),
        ('Quality signal', fmt(assessment.answer_confidence if assessment else None, '.0%')),
        ('Evidence coverage', fmt(assessment.evidence_coverage if assessment else None, '.0%')),
    ])
    if assessment:
        st.write('Verification:', {True: 'Confirmed', False: 'Disagreed', None: 'No verdict'}[assessment.verification])
        for finding in assessment.findings:
            st.write(finding)
    show_sources(trace)
    with st.expander('Execution details'):
        if trace.classification:
            st.json(trace.classification.model_dump(mode='json'))
        st.json(trace.usage.model_dump(mode='json'))
        st.dataframe([item.model_dump(mode='json') for item in trace.events], hide_index=True)


def show_sources(trace: Trace):
    if trace.sources:
        with st.expander('Source excerpts'):
            for source in trace.sources:
                location = f' · page {source.page}' if source.page else ''
                st.text(f'[{source.id}] {source.name}{location}')
                if source.url:
                    st.link_button('Open source', source.url, key=f'source-{trace.id}-{source.id}')
                st.text(source.text)


GRAPH_COLORS = {
    Status.COMPLETED: '#167361', Status.RUNNING: '#2d5da1', Status.FAILED: '#9c3d47',
    Status.SKIPPED: '#4a586d', Status.ESCALATED: '#7555a3', Status.UNCERTAIN: '#8d611b',
    Status.CANCELLED: '#4a586d', Status.TIMED_OUT: '#9c3d47',
}


def graph_for(trace: Trace) -> Digraph:
    graph = Digraph(graph_attr={'rankdir': 'LR', 'bgcolor': 'transparent'})
    graph.attr('node', shape='box', style='rounded,filled', fontcolor='white', color='#516079')
    graph.attr('edge', color='#7890a5')
    for index, item in enumerate(trace.events):
        label = f'{item.component}\n{item.status.value} · {item.duration_ms:.1f} ms'
        graph.node(str(index), label=escape(label), fillcolor=GRAPH_COLORS[item.status])
        if index:
            graph.edge(str(index - 1), str(index))
    return graph


def execution_graph(service: NeuroRoute):
    st.title('Execution Graph')
    traces = service.store.recent(50)
    if not traces:
        st.info('Submit a request in Playground to inspect its execution graph.')
        return
    lookup = {trace.id: trace for trace in traces}
    default = st.session_state.get('last_trace')
    options = list(lookup)
    selected = st.selectbox(
        'Execution', options, index=options.index(default) if default in options else 0,
        format_func=lambda identity: f'{lookup[identity].status.value} · {lookup[identity].request.prompt[:90]}',
    )
    trace = service.store.get(selected)
    if trace.events:
        st.graphviz_chart(graph_for(trace))
        index = st.selectbox('Inspect a step', range(len(trace.events)),
                             format_func=lambda i: f'{i + 1}. {trace.events[i].component}')
        st.json(trace.events[index].model_dump(mode='json'))
    else:
        st.info('This execution has no recorded steps yet.')


def analytics_page(service: NeuroRoute, settings: Settings):
    st.title('Routing Analytics')
    traces = active_traces(service, settings)
    if not traces:
        st.info('No executions recorded for this provider.')
        return
    overall = summarize(traces)
    metrics(st.columns(3), [
        ('Execution success rate', fmt(overall.success_rate, '.0%')),
        ('Escalation rate', fmt(overall.escalation_rate, '.0%')),
        ('Quality signal', fmt(overall.quality, '.0%')),
    ])
    routes = by_path(traces)
    left, right = st.columns(2)
    with left:
        st.subheader('Pathway distribution')
        bar(list(routes), [len(group) for group in routes.values()], 'Pathway', 'Requests')
    with right:
        st.subheader('Average latency by pathway')
        bar(list(routes), [summarize(group).latency_ms for group in routes.values()], 'Pathway', 'Latency (ms)')
    left, right = st.columns(2)
    with left:
        st.subheader('Quality by task category')
        tasks = {}
        for trace in traces:
            if trace.classification and trace.assessment:
                tasks.setdefault(trace.classification.task.value, []).append(trace.assessment.answer_confidence)
        bar(list(tasks), [mean(values) for values in tasks.values()], 'Task category', 'Mean quality signal')
    with right:
        st.subheader('Estimated cost by pathway')
        costs = {path: summarize(group).cost for path, group in routes.items()}
        known = {path: value / summarize(routes[path]).count for path, value in costs.items() if value is not None}
        if known:
            bar(list(known), list(known.values()), 'Pathway', 'Mean estimated cost (USD)')
        else:
            st.info('Cost is unavailable in mock mode and when model pricing is incomplete.')
    st.subheader('Model utilization')
    usage = service.store.model_usage(settings.provider)
    bar(list(usage), list(usage.values()), 'Model', 'Completed calls')


def arena(service: NeuroRoute, settings: Settings):
    st.title('Benchmark Arena')
    st.write('Compare fixed and adaptive execution on the same cases with the same scoring rules.')
    if settings.provider == 'mock':
        st.info('Mock runs exercise the benchmark harness. Use live runs for model-quality and cost comparisons.')
    repetitions = st.number_input('Repetitions per case and mode', min_value=1, max_value=10, value=1)
    if st.button('Run comparison', type='primary'):
        try:
            with st.spinner('Running paired benchmark…'):
                run_benchmark(service, settings, int(repetitions))
        except (ToolError, ProviderError) as exc:
            st.error(str(exc))
    runs = [BenchmarkRun.model_validate_json(payload) for payload in service.store.recent_benchmarks()]
    if not runs:
        st.info('No saved benchmark runs.')
        return
    index = st.selectbox('Saved run', range(len(runs)),
                         format_func=lambda i: f'{runs[i].provider} · {runs[i].created_at:%Y-%m-%d %H:%M UTC} · {runs[i].id[:8]}')
    run = runs[index]
    baseline, adaptive = (run.summary(mode) for mode in (Mode.BASELINE, Mode.ADAPTIVE))
    st.caption(f'Dataset {run.dataset_version} · {run.provider} · {run.repetitions} repetition(s)')
    st.dataframe([
        {
            'Mode': title, 'Avg latency (ms)': round(result.avg_latency_ms, 1),
            'Median latency (ms)': round(result.median_latency_ms, 1), 'Avg cost (USD)': result.avg_cost,
            'Total cost (USD)': result.total_cost, 'Success': fmt(result.success_rate, '.0%'),
            'Rubric quality': fmt(result.quality, '.0%'), 'Escalations': fmt(result.escalation_rate, '.0%'),
        } for title, result in [('Fixed baseline', baseline), ('Adaptive', adaptive)]
    ], hide_index=True)
    if run.provider != 'mock':
        metrics(st.columns(2), [
            ('Average latency improvement', fmt(relative_gain(baseline.avg_latency_ms, adaptive.avg_latency_ms), '.1%')),
            ('Estimated cost savings', fmt(relative_gain(baseline.total_cost, adaptive.total_cost), '.1%')),
        ])
    with st.expander('Per-case results'):
        st.dataframe([{
            'Case': item.case_id, 'Repeat': item.repetition, 'Mode': item.mode.value, 'Passed': item.passed,
            'Rubric score': item.score, 'Status': item.trace.status.value, 'Trace': item.trace.id,
        } for item in run.results], hide_index=True)
    st.download_button('Download raw results', run.model_dump_json(indent=2), f'{run.id}.json', 'application/json')


def settings_page(base: Settings, active: Settings, service: NeuroRoute):
    st.title('Settings')
    st.caption('Changes apply to this browser session. Credentials and provider URL are managed in the environment.')
    with st.form('settings_form'):
        providers = ['mock', 'local', 'openai-compatible']
        provider = st.selectbox('Provider', providers, index=providers.index(active.provider))
        models = {role + '_model': st.text_input(role.title() + ' model ID', getattr(active, role + '_model'))
                  for role in ('fast', 'capable', 'verifier')}
        left, right = st.columns(2)
        with left:
            threshold = st.slider('Quality threshold', 0.0, 1.0, active.quality_threshold)
            retrieval = st.slider('Retrieval threshold', 0.0, 1.0, active.retrieval_threshold)
            fast_words = st.number_input('Fast-path word limit', 3, 200, active.fast_word_limit)
        with right:
            seconds = st.number_input('Deadline (seconds)', 0.0, 300.0, active.budget.seconds)
            calls = st.number_input('Model call limit', 1, 12, active.budget.model_calls)
            escalations = st.number_input('Escalation limit', 0, 3, active.budget.escalations)
            retries = st.number_input('Transient provider retry limit', 0, 3, active.budget.retries)
            output = st.number_input('Output token ceiling', 64, 8192, active.budget.output_tokens)
            use_cap = st.checkbox('Enable estimated cost cap', active.budget.max_cost is not None)
            cap = st.number_input('Maximum estimated cost (USD)', min_value=0.0,
                                  value=active.budget.max_cost or 0.0, format='%.6f')
        submitted = st.form_submit_button('Apply settings', type='primary')
    if submitted:
        try:
            limits = BudgetLimits(seconds=seconds, model_calls=calls, escalations=escalations, retries=retries,
                                  output_tokens=output, max_cost=cap if use_cap else None)
            updates = {
                'provider': provider, 'budget': limits, 'quality_threshold': threshold,
                'fast_word_limit': fast_words, 'retrieval_threshold': retrieval, **models,
            }
            # Deployment prices are tied to the originally configured model IDs.
            for role in ('fast', 'capable', 'verifier'):
                if models[role + '_model'] != getattr(base, role + '_model'):
                    updates[role + '_input_price'] = updates[role + '_output_price'] = None
            values = {field: getattr(base, field) for field in Settings.model_fields}
            st.session_state['settings'] = Settings.model_validate(values | updates)
            st.rerun()
        except ValidationError:
            st.error('Check that model IDs and numerical limits are valid.')
    st.subheader('Provider availability')
    st.dataframe([{
        'Role': item.role, 'Model': item.id, 'Available': item.available,
        'Context tokens': item.context, 'Pricing configured': item.cost(1, 1) is not None,
    } for item in service.executor.registry.models.values()], hide_index=True)
