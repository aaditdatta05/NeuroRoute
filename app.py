import hashlib

import streamlit as st
from pydantic import ValidationError

from neuroroute.config import Settings
from neuroroute.service import NeuroRoute


st.set_page_config(page_title='NeuroRoute', layout='wide')
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 1360px; padding-top: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #26344a;}
[data-testid="stMetric"] {background: #131d2c; border: 1px solid #28364c;
border-radius: 12px; padding: .85rem 1rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def service_for(config_key: str, _settings: Settings) -> NeuroRoute:
    return NeuroRoute(_settings)


try:
    base = Settings.from_env()
    active = st.session_state.get('settings', base)
except ValidationError:
    st.error('NeuroRoute settings are invalid. Check numerical limits and the provider endpoint in the environment.')
    st.stop()

keys = (active.api_key, active.brave_api_key)
fingerprint = hashlib.sha256(
    '\0'.join(key.get_secret_value() if key else '' for key in keys).encode()
).hexdigest()
service = service_for(active.model_dump_json() + fingerprint, active)
st.session_state.page_context = (service, active, base)
st.sidebar.title('NeuroRoute')
st.sidebar.caption('Adaptive execution monitor')
st.sidebar.caption('Mode: deterministic mock' if active.provider == 'mock' else 'Mode: live provider')

navigation = st.navigation([
    st.Page('pages/overview.py', title='Overview', default=True),
    st.Page('pages/playground.py', title='Playground'),
    st.Page('pages/execution_graph.py', title='Execution Graph', url_path='execution-graph'),
    st.Page('pages/analytics.py', title='Routing Analytics'),
    st.Page('pages/benchmarks.py', title='Benchmark Arena'),
    st.Page('pages/settings.py', title='Settings'),
])
navigation.run()
