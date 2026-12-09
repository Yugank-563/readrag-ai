# ──────────────────────────────────────────────────────────────────────────────
#  rag_backend.py  —  Pure LangChain RAG pipeline (no Streamlit here)
# ──────────────────────────────────────────────────────────────────────────────

from functools import lru_cache
from dotenv import load_dotenv
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


# ─── Constants ────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL       = "openai/gpt-oss-120b"
WHISPER_MODEL   = "whisper-large-v3-turbo"
CHUNK_SIZE      = 1000
CHUNK_OVERLAP   = 200
RETRIEVER_K     = 4
MAX_HISTORY     = 10


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _format_docs(retrieved_docs: list, intro_context: str = "") -> str:
    sections = []
    seen = set()

    if intro_context:
        sections.append(f"[Document Opening Excerpt]\n{intro_context}")
        seen.add(intro_context.strip())

    excerpts = []
    for doc in retrieved_docs:
        text = doc.page_content.strip()
        if text and text not in seen:
            seen.add(text)
            excerpts.append(text)

    if excerpts:
        sections.append("[Relevant Excerpts]\n" + "\n\n".join(excerpts))

    return "\n\n".join(sections)


def transcribe_audio(audio_bytes: bytes, filename: str = "voice.wav") -> str:
    """Transcribe user voice audio bytes to text using Groq Whisper."""
    if not audio_bytes:
        return ""
    client = Groq()
    result = client.audio.transcriptions.create(
        model=WHISPER_MODEL,
        file=(filename, audio_bytes),
    )
    return (result.text or "").strip()


def _contextualize_query(llm: ChatGroq, history: list, question: str) -> str:
    """Rewrite a follow-up question into a standalone search query using recent history."""
    if not history:
        return question

    recent_turns = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in history[-4:]
    )
    prompt = [
        SystemMessage(content=(
            "Rewrite the user's latest question into a clear standalone search query "
            "using the recent conversation so a document search engine can find the right context. "
            "Return ONLY the rewritten search query, with no explanation or quotes."
        )),
        HumanMessage(content=f"Recent conversation:\n{recent_turns}\n\nLatest question: {question}"),
    ]
    rewritten = (llm.invoke(prompt).content or "").strip()
    return rewritten or question


def _build_chat_messages(context: str, history: list, question: str) -> list:
    """
    Construct the full message list for ChatGroq:

        SystemMessage  — persona + context (PDF chunks)
        HumanMessage   ─┐
        AIMessage      ─┤  ← prior turns from history
        HumanMessage   ─┘
        HumanMessage   — current question  (always last)
    """
    messages = [
        SystemMessage(content=(
            "You are ReadRAG, a helpful and conversational assistant. "
            "Base every answer strictly on the document context provided below — never guess, "
            "make assumptions, or add outside knowledge that is not written in the PDF. "
            "Always follow the user's requested format or constraint (for example, if they ask to answer in "
            "'yes or no', 'one word', 'bullet points', or 'a short summary', strictly match that format). "
            "Otherwise, write in clear, simple, everyday words that are easy to understand, "
            "and explain the facts naturally in your own words rather than copying bullet points word-for-word. "
            "When the user asks about 'the PDF', 'this document', or wants an overview or summary, "
            "give a simple, accurate summary using only the document context below. "
            "If the document context does not mention the answer, clearly say you don't know because it is not in the PDF.\n\n"
            f"Document Context:\n{context}"
        ))
    ]

    # Replay recent prior turns as proper chat roles
    for msg in history[-MAX_HISTORY:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    # Current question always goes last as a HumanMessage
    messages.append(HumanMessage(content=question))

    return messages


# ─── Core pipeline ────────────────────────────────────────────────────────────

def load_and_split_pdfs(file_paths: list) -> list:
    splitter   = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    all_chunks = []
    for path in file_paths:
        loader = PyPDFLoader(path)
        chunks = splitter.split_documents(loader.lazy_load())
        all_chunks.extend(chunks)
    if not all_chunks:
        raise ValueError(
            "No readable text was found in the uploaded PDF(s). "
            "If your PDF contains scanned images, please run OCR on it first."
        )
    return all_chunks


@lru_cache(maxsize=1)
def _get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace embedding model across uploads."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_vector_store(chunks: list) -> FAISS:
    return FAISS.from_documents(chunks, _get_embeddings())


def build_retriever(vector_store: FAISS):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )


def build_rag_chain(retriever, intro_context: str = ""):
    """
    Chain input : {"question": str, "history": list}
    Chain output: answer string

    Flow:
        RunnableParallel → retrieves context, passes question & history through
        RunnableLambda   → assembles proper ChatPromptTemplate message list
        ChatGroq         → responds as a conversational agent
        StrOutputParser  → extracts plain string
    """
    llm         = ChatGroq(model=LLM_MODEL, temperature=0.25)
    rewrite_llm = ChatGroq(model=LLM_MODEL, temperature=0.0, max_tokens=100)
    parser      = StrOutputParser()

    # Step 1 — contextualize follow-ups, retrieve context, pass question & history through
    def retrieve_context(inputs: dict) -> str:
        search_query = _contextualize_query(rewrite_llm, inputs["history"], inputs["question"])
        docs = retriever.invoke(search_query)
        return _format_docs(docs, intro_context=intro_context)

    parallel_chain = RunnableParallel({
        "context" : RunnableLambda(retrieve_context),
        "question": lambda x: x["question"],
        "history" : lambda x: x["history"],
    })

    # Step 2 — build the ChatPromptTemplate message list from the parallel output
    def assemble_messages(inputs: dict) -> list:
        return _build_chat_messages(
            context  = inputs["context"],
            history  = inputs["history"],
            question = inputs["question"],
        )

    message_builder = RunnableLambda(assemble_messages)

    return parallel_chain | message_builder | llm | parser


def process_pdfs(file_paths: list):
    """Load PDFs → embed → return a ready-to-use chain."""
    chunks        = load_and_split_pdfs(file_paths)
    intro_context = "\n\n".join(c.page_content.strip() for c in chunks[:2] if c.page_content.strip())
    vector_store  = build_vector_store(chunks)
    retriever     = build_retriever(vector_store)
    return build_rag_chain(retriever, intro_context=intro_context)


def ask(chain, question: str, messages: list = None) -> str:
    """
    Invoke the RAG chain.

    Args:
        chain    : returned by process_pdfs()
        question : current user question (NOT yet in messages)
        messages : all prior turns as [{"role": "user"|"assistant", "content": str}]

    Returns:
        Answer string from ChatGroq.
    """
    return chain.invoke({
        "question": question,
        "history" : messages or [],   # raw list — _build_chat_messages handles formatting
    })