"""Lightweight Streamlit entry for the original trained MAE demonstration."""
import streamlit as st
import streamlit.components.v1 as components

DEMO = 'https://faizan11112-ddpm-face-generator.hf.space/mae/'
SOURCE = 'https://huggingface.co/spaces/Faizan11112/ddpm-face-generator/tree/main/apps/mae'

st.set_page_config(page_title='Masked Autoencoder / ViT', page_icon='🖼️', layout='wide')
st.title('Masked Autoencoder / ViT')
st.write('Reconstruct masked patches using the original model architecture and trained epoch-28 checkpoint.')
left, right = st.columns(2)
with left:
    st.link_button('Open full reconstruction demo', DEMO, use_container_width=True)
with right:
    st.link_button('View inference source', SOURCE, use_container_width=True)
st.caption('Model inference runs on the shared CPU host. First use can take time. The embedded app shows per-image visualization scores, not a dataset benchmark.')
components.iframe(DEMO, height=1100, scrolling=True)
