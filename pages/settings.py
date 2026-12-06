import streamlit as st

from neuroroute.ui import settings_page

service, active, base = st.session_state.page_context
settings_page(base, active, service)
