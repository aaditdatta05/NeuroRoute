import streamlit as st

from neuroroute.ui import arena

service, active, _ = st.session_state.page_context
arena(service, active)
