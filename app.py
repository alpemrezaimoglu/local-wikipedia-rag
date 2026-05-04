"""
Streamlit chat app for local Wikipedia RAG.
"""

import streamlit as st

from generate import generate_answer
from retrieve import retrieve_context

st.set_page_config(page_title="Local Wikipedia RAG Assistant", page_icon="📚", layout="centered")
st.title("📚 Local Wikipedia RAG Assistant")
st.caption("Ask about famous people and places using local Ollama + ChromaDB.")

if "history" not in st.session_state:
    st.session_state.history = []

if "last_context" not in st.session_state:
    st.session_state.last_context = []

query = st.text_input("Your question", placeholder="Example: Compare Lionel Messi and Cristiano Ronaldo.")

col1, col2 = st.columns([1, 1])
with col1:
    ask_clicked = st.button("Generate Answer", type="primary")
with col2:
    if st.button("Clear / Reset Chat"):
        st.session_state.history = []
        st.session_state.last_context = []
        st.rerun()

if ask_clicked:
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        try:
            context = retrieve_context(query, top_k=5)
            answer = generate_answer(query, context)
            st.session_state.last_context = context
            st.session_state.history.append({"question": query, "answer": answer})
        except RuntimeError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

if st.session_state.history:
    st.subheader("Chat History")
    for item in reversed(st.session_state.history):
        st.markdown(f"**Q:** {item['question']}")
        st.markdown(f"**A:** {item['answer']}")
        st.divider()

show_sources = st.checkbox("Show retrieved source chunks")
if show_sources and st.session_state.last_context:
    st.subheader("Retrieved Chunks")
    for i, chunk in enumerate(st.session_state.last_context, start=1):
        with st.expander(f"Chunk {i} - {chunk.get('source', 'Unknown source')}"):
            st.write(f"Type: {chunk.get('type', '')}")
            st.write(f"Entity: {chunk.get('entity', '')}")
            st.write(chunk.get("text", ""))
