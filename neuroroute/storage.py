from collections import Counter
from pathlib import Path

from sqlalchemy import Column, ForeignKey, Integer, MetaData, String, Table, URL, create_engine, event, func, select
from sqlalchemy.dialects.sqlite import insert

from neuroroute.schemas import Event, Status, Trace


metadata = MetaData()
traces = Table(
    'traces', metadata,
    Column('id', String, primary_key=True),
    Column('created_at', String, nullable=False, index=True),
    Column('payload', String, nullable=False),
)
events = Table(
    'events', metadata,
    Column('trace_id', ForeignKey('traces.id'), primary_key=True),
    Column('sequence', Integer, primary_key=True),
    Column('payload', String, nullable=False),
)
benchmarks = Table(
    'benchmarks', metadata,
    Column('id', String, primary_key=True),
    Column('created_at', String, nullable=False, index=True),
    Column('payload', String, nullable=False),
)


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(URL.create('sqlite', database=str(path)), connect_args={'timeout': 10})

        @event.listens_for(self.engine, 'connect')
        def configure(connection, record):
            connection.execute('PRAGMA foreign_keys = ON')

        with self.engine.begin() as connection:
            connection.exec_driver_sql('PRAGMA journal_mode = WAL')
            metadata.create_all(connection)

    def save(self, trace: Trace) -> None:
        with self.engine.begin() as connection:
            statement = insert(traces).values(
                id=trace.id, created_at=trace.created_at.isoformat(),
                payload=trace.model_dump_json(exclude={'events'}),
            )
            connection.execute(statement.on_conflict_do_update(
                index_elements=['id'], set_={'payload': statement.excluded.payload},
            ))
            if trace.events:
                statement = insert(events)
                connection.execute(statement.on_conflict_do_update(
                    index_elements=['trace_id', 'sequence'], set_={'payload': statement.excluded.payload},
                ), [
                    {'trace_id': trace.id, 'sequence': index, 'payload': item.model_dump_json()}
                    for index, item in enumerate(trace.events)
                ])

    def get(self, trace_id: str) -> Trace | None:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(traces.c.payload, events.c.payload.label('event_payload'))
                .outerjoin(events, traces.c.id == events.c.trace_id)
                .where(traces.c.id == trace_id)
                .order_by(events.c.sequence)
            ).all()
        if not rows:
            return None
        trace = Trace.model_validate_json(rows[0].payload)
        trace.events = [Event.model_validate_json(row.event_payload) for row in rows if row.event_payload]
        return trace

    def recent(self, limit: int | None = None) -> list[Trace]:
        statement = select(traces.c.payload).order_by(traces.c.created_at.desc())
        if limit is not None:
            statement = statement.limit(limit)
        with self.engine.connect() as connection:
            return [Trace.model_validate_json(payload) for payload in connection.scalars(statement)]

    def save_benchmark(self, run_id: str, created_at: str, payload: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(insert(benchmarks).values(id=run_id, created_at=created_at, payload=payload))

    def model_usage(self, provider: str) -> Counter[str]:
        component = func.json_extract(events.c.payload, '$.component')
        statement = select(component, func.count()).select_from(events.join(traces)).where(
            func.json_extract(traces.c.payload, '$.provider') == provider,
            func.json_extract(events.c.payload, '$.status') == Status.COMPLETED.value,
            component.like('Model · %'),
        ).group_by(component)
        with self.engine.connect() as connection:
            return Counter({name.removeprefix('Model · '): count for name, count in connection.execute(statement)})

    def recent_benchmarks(self, limit: int = 30) -> list[str]:
        with self.engine.connect() as connection:
            return list(connection.scalars(
                select(benchmarks.c.payload).order_by(benchmarks.c.created_at.desc()).limit(limit)
            ))
