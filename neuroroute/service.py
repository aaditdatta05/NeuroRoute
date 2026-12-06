from neuroroute.config import Settings
from neuroroute.executor import Executor
from neuroroute.retrieval import Documents, Encoder
from neuroroute.storage import Store
from neuroroute.tools import ToolRegistry
from neuroroute.websearch import brave_search


class NeuroRoute:
    def __init__(self, settings: Settings, encoder: Encoder | None = None):
        self.store = Store(settings.data_dir / 'neuroroute.sqlite3')
        self.documents = Documents(settings, self.store, encoder)
        self.tools = ToolRegistry()
        self.tools.tools['retrieve'] = self.documents.as_tool()
        if settings.brave_api_key:
            self.tools.tools['web'] = brave_search(settings.brave_api_key)
        self.executor = Executor(settings, self.store, tools=self.tools)
