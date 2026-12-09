import os
import tempfile
import streamlit as st
from rag_backend import process_pdfs, ask, transcribe_audio


# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="ReadRAG — AI Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ─── Session State Initialization ─────────────────────────────────────────────
# Initialize BEFORE using any session state variables

if "chain" not in st.session_state:
    st.session_state.chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdfs_processed" not in st.session_state:
    st.session_state.pdfs_processed = False

if "uploaded_files_count" not in st.session_state:
    st.session_state.uploaded_files_count = 0

if "uploaded_files_sig" not in st.session_state:
    st.session_state.uploaded_files_sig = []


# ─── Custom CSS (Dark Mode) ──────────────────────────────────────────────────

st.markdown("""
    <style>
    .stApp {
        background-color: #1a1a1a;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #64b5f6;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #b0b0b0;
        text-align: center;
        margin-bottom: 2rem;
    }
    div[data-testid="stChatMessage"]:has(.user-role-badge) {
        background-color: #1e3a5f;
        border-left: 4px solid #4a9eff;
        border-radius: 0.8rem;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    div[data-testid="stChatMessage"]:has(.assistant-role-badge) {
        background-color: #2d2d2d;
        border-left: 4px solid #66bb6a;
        border-radius: 0.8rem;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .message-role {
        font-weight: 600;
        margin-bottom: 0.35rem;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stChatMessage"] .stMarkdown p,
    div[data-testid="stChatMessage"] .stMarkdown li {
        line-height: 1.6;
        color: #e0e0e0;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
        font-weight: 600;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #242424;
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }
    /* Input fields */
    .stTextInput>div>div>input {
        background-color: #2d2d2d;
        color: #e0e0e0;
    }
    /* Info boxes */
    .stAlert {
        background-color: #2d2d2d;
        color: #e0e0e0;
    }
    </style>
""", unsafe_allow_html=True)


# ─── Helper Functions ─────────────────────────────────────────────────────────

def save_uploaded_files(uploaded_files, temp_dir: str):
    """Save uploaded PDFs into temp_dir with collision-safe names."""
    file_paths = []
    for idx, uploaded_file in enumerate(uploaded_files):
        safe_name = os.path.basename(uploaded_file.name)
        file_path = os.path.join(temp_dir, f"{idx}_{safe_name}")
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_paths.append(file_path)
    return file_paths


def process_uploaded_pdfs(uploaded_files):
    """Process PDFs and initialize the RAG chain."""
    with st.spinner("🔄 Processing PDFs... This may take a moment."):
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                file_paths = save_uploaded_files(uploaded_files, temp_dir)
                st.session_state.chain = process_pdfs(file_paths)
            st.session_state.pdfs_processed = True
            st.session_state.uploaded_files_count = len(uploaded_files)
            st.session_state.uploaded_files_sig = [(f.name, f.size) for f in uploaded_files]
            st.success(f"✅ Successfully processed {len(uploaded_files)} PDF(s)!")
        except ValueError as e:
            st.error(f"⚠️ {str(e)}")
        except Exception as e:
            st.error(f"❌ Failed to process PDFs: {str(e)}")


def clear_conversation():
    """Clear the conversation history."""
    st.session_state.messages = []
    st.rerun()


def reset_all():
    """Reset everything including uploaded PDFs."""
    st.session_state.chain = None
    st.session_state.messages = []
    st.session_state.pdfs_processed = False
    st.session_state.uploaded_files_count = 0
    st.session_state.uploaded_files_sig = []
    st.rerun()


def submit_question(question_text: str):
    """Append user question, invoke RAG chain, and store the response."""
    st.session_state.messages.append({
        "role": "user",
        "content": question_text
    })

    with st.spinner("🤔 Thinking..."):
        try:
            history = st.session_state.messages[:-1]
            response = ask(
                chain=st.session_state.chain,
                question=question_text,
                messages=history
            )
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })
            st.rerun()
        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")
            st.session_state.messages.pop()


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 📁 Document Upload")
    
    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF files to analyze",
        key="pdf_uploader"
    )
    
    if uploaded_files:
        current_sig = [(f.name, f.size) for f in uploaded_files]
        if current_sig != st.session_state.uploaded_files_sig:
            if st.button("🚀 Process PDFs", type="primary"):
                process_uploaded_pdfs(uploaded_files)
    
    st.markdown("---")
    
    # Status indicator
    if st.session_state.pdfs_processed:
        st.success(f"✓ {st.session_state.uploaded_files_count} PDF(s) loaded")
    else:
        st.info("📤 Please upload PDF files to begin")
    
    st.markdown("---")
    
    # Action buttons
    st.markdown("### ⚙️ Actions")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", disabled=not st.session_state.messages):
            clear_conversation()
    
    with col2:
        if st.button("🔄 Reset All", disabled=not st.session_state.pdfs_processed):
            reset_all()
    
    st.markdown("---")
    
    # Instructions
    st.markdown("### 📖 How to Use")
    st.markdown("""
    1. **Upload** one or more PDF files
    2. Click **Process PDFs** button
    3. **Ask questions** about the documents
    4. View **answers** based on document content
    """)
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    **ReadRAG** uses **RAG (Retrieval-Augmented Generation)** 
    to answer questions from your uploaded PDF documents.
    
    - **Model:** GPT-OSS 120B (Groq)
    - **Embeddings:** HuggingFace MiniLM
    - **Vector Store:** FAISS
    """)


# ─── Main Content ─────────────────────────────────────────────────────────────

# Header
st.markdown('<div class="main-header">📚 ReadRAG — AI Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask questions about your uploaded PDF documents</div>', unsafe_allow_html=True)

if not os.getenv("GROQ_API_KEY"):
    st.error("❌ `GROQ_API_KEY` is missing. Add it to your `.env` file and restart the app.")
    st.stop()

# Main chat area
if not st.session_state.pdfs_processed:
    st.info("👈 Please upload and process PDF files from the sidebar to get started!")
else:
    # Display chat history
    if st.session_state.messages:
        st.markdown("### 💬 Conversation History")
        
        for message in st.session_state.messages:
            role = message["role"]
            content = message["content"]
            if role == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(
                        '<div class="message-role user-role-badge" style="color: #4a9eff;">You</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(content)
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(
                        '<div class="message-role assistant-role-badge" style="color: #66bb6a;">Assistant</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(content)
    else:
        st.markdown("### 💬 Start a Conversation")
        st.info("👇 Type your question below to get started!")
    
    # Chat input with built-in microphone button
    st.markdown("---")
    prompt = st.chat_input(
        "Ask a question about your documents...",
        accept_audio=True,
        key="chat_input",
    )

    if prompt:
        question_text = (prompt.text or "").strip()
        audio_file = getattr(prompt, "audio", None)

        if audio_file is not None:
            with st.spinner("🎙️ Transcribing voice message..."):
                try:
                    spoken_text = transcribe_audio(
                        audio_file.getvalue(),
                        filename=getattr(audio_file, "name", "voice.wav") or "voice.wav",
                    )
                except Exception as e:
                    st.error(f"❌ Voice transcription failed: {str(e)}")
                    spoken_text = ""
            if spoken_text:
                question_text = (
                    f"{question_text}\n{spoken_text}".strip()
                    if question_text
                    else spoken_text
                )
            elif not question_text:
                st.warning("⚠️ Could not hear any speech in the recording. Please try again.")

        if question_text:
            submit_question(question_text)