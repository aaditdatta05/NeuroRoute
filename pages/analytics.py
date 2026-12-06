import streamlit as st

from neuroroute.ui import analytics_page

service, active, _ = st.session_state.page_context
analytics_page(service, active)
