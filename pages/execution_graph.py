import streamlit as st

from neuroroute.ui import execution_graph

service, _, _ = st.session_state.page_context
execution_graph(service)
