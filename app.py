"""
app.py
------
Multi-PDF Q&A Chatbot UI.
Run with: streamlit run app.py

What's new vs your first project:
- Upload multiple PDFs at once
- See which file each answer came from
- Full conversation history with memory
- Clean chat bubble interface
"""

import streamlit as st
import tempfile
import os
from rag_engine import process_multiple_pdfs, build_conversational_chain, ask_question

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-PDF AI Chatbot",
    page_icon="📚",
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .answer-box {
        background-color: #f0f4ff;
        border-left: 4px solid #4A6CF7;
        padding: 16px;
        border-radius: 8px;
        margin-top: 8px;
        color: #1a1a2e !important;
    }
    .source-box {
        background-color: #f9fafb;
        border: 1px solid #e5e7eb;
        padding: 10px 14px;
        border-radius: 8px;
        margin-top: 6px;
        font-size: 12px;
        color: #4b5563 !important;
    }
    .file-badge {
        background-color: #dbeafe;
        color: #1e3a8a !important;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        margin-right: 6px;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "chain" not in st.session_state:
    st.session_state.chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "processed" not in st.session_state:
    st.session_state.processed = False

# ── Layout: sidebar + main ────────────────────────────────────────────────────
with st.sidebar:
    st.header("📚 Upload Your PDFs")
    st.caption("Upload one or more PDF files to chat across all of them")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,   # KEY DIFFERENCE from project 1
        help="Hold Cmd (Mac) or Ctrl (Windows) to select multiple files"
    )

    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) selected:**")
        for f in uploaded_files:
            st.markdown(
                f'<span class="file-badge">📄 {f.name}</span>',
                unsafe_allow_html=True
            )

        process_btn = st.button(
            "Process PDFs",
            type="primary",
            use_container_width=True
        )

        if process_btn:
            with st.spinner(f"Processing {len(uploaded_files)} PDF(s)..."):
                tmp_paths = []

                # Save all uploaded files to temp paths
                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_paths.append(tmp.name)

                # Process all PDFs together into one vectorstore
                vectorstore = process_multiple_pdfs(tmp_paths)
                st.session_state.chain = build_conversational_chain(vectorstore)
                st.session_state.uploaded_files = [f.name for f in uploaded_files]
                st.session_state.chat_history = []
                st.session_state.processed = True

                # Clean up temp files
                for path in tmp_paths:
                    os.unlink(path)

            st.success(f"✅ {len(uploaded_files)} PDF(s) ready!")

    st.divider()

    if st.session_state.processed:
        st.markdown("**Loaded files:**")
        for fname in st.session_state.uploaded_files:
            st.markdown(f"- {fname}")
        st.divider()

    st.markdown("**How it works:**")
    st.markdown("1. Upload multiple PDFs")
    st.markdown("2. All PDFs indexed together")
    st.markdown("3. Ask questions across all files")
    st.markdown("4. AI tells you which file answered")
    st.markdown("5. It remembers the conversation")
    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("📚 Multi-PDF AI Chatbot")
st.caption("Chat across multiple documents simultaneously — powered by RAG + Memory + Groq")
st.divider()

if not st.session_state.processed:
    st.info("👈 Upload your PDFs from the sidebar and click **Process PDFs** to get started.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### What you can do")
        st.markdown("- Upload 2–10 PDFs at once")
        st.markdown("- Ask questions across all files")
        st.markdown("- Compare content between docs")

    with col2:
        st.markdown("### Try asking")
        st.markdown("- 'Summarize all documents'")
        st.markdown("- 'What does file X say about Y?'")
        st.markdown("- 'Compare the two documents'")

    with col3:
        st.markdown("### What's new vs v1")
        st.markdown("- Multiple PDFs supported")
        st.markdown("- Conversation memory")
        st.markdown("- Source file tracking")

else:
    # Show conversation history
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["question"])
        with st.chat_message("assistant"):
            st.markdown(
                f'<div class="answer-box">{chat["answer"]}</div>',
                unsafe_allow_html=True
            )
            if chat["sources"]:
                sources_html = " ".join([
                    f'<span class="file-badge">📌 {s}</span>'
                    for s in chat["sources"]
                ])
                st.markdown(
                    f'<div class="source-box">Sources: {sources_html}</div>',
                    unsafe_allow_html=True
                )

    # Question input
    question = st.chat_input(
        "Ask anything across your uploaded documents..."
    )

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching across all documents..."):
                result = ask_question(st.session_state.chain, question)

            st.markdown(
                f'<div class="answer-box">{result["answer"]}</div>',
                unsafe_allow_html=True
            )
            if result["sources"]:
                sources_html = " ".join([
                    f'<span class="file-badge">📌 {s}</span>'
                    for s in result["sources"]
                ])
                st.markdown(
                    f'<div class="source-box">Sources: {sources_html}</div>',
                    unsafe_allow_html=True
                )

        st.session_state.chat_history.append({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"]
        })
