import streamlit as st

from neuroroute.ui import playground

service, active, _ = st.session_state.page_context
playground(service, active)
