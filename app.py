"""
AI Coding Assistant — Streamlit App

Implements the full architecture:

    User Query -> Intent Classification -> Router
        -> EXPLAIN_CODE -> LLM (no RAG) -> Answer
        -> GENERATE_CODE -> RAG Retrieval -> Relevance Check
              -> RELEVANT      -> LLM -> Generated Code -> (optional) Code Runner
              -> NOT_RELEVANT  -> Ask user for solution -> Store in Chroma

Plus: chat UI, conversation history, streaming responses, syntax-highlighted
code blocks, a "Run Code" button wired to the Code Runner Tool, and a memory
visualization panel in the sidebar.
"""
import re
import streamlit as st

from src.config import settings
from src.llm_client import LLMClient
from src.classifier import IntentClassifier, Intent
from src.memory.conversation_memory import ConversationMemory
from src.rag.vector_store import ChromaVectorStore
from src.rag.retriever import Retriever
from src.rag.relevance_checker import RelevanceChecker
from src.rag.feedback_store import FeedbackStore
from src.pipelines.explain_pipeline import ExplainPipeline
from src.pipelines.generate_pipeline import GeneratePipeline
from src.router import Router
from src.tools.code_executor import CodeExecutor

st.set_page_config(page_title="AI Coding Assistant", page_icon="🧠", layout="wide")

CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


# import logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



# --------------------------------------------------------------------------- #
# Initialization (cached across reruns within a session)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def init_backend():
    llm = LLMClient()
    classifier = IntentClassifier(llm)
    vector_store = ChromaVectorStore()
    retriever = Retriever(vector_store)
    relevance_checker = RelevanceChecker(llm)
    feedback_store = FeedbackStore(vector_store)
    explain_pipeline = ExplainPipeline(llm)
    generate_pipeline = GeneratePipeline(llm, retriever, relevance_checker)
    router = Router(explain_pipeline, generate_pipeline)
    code_executor = CodeExecutor()
    return {
        "llm": llm,
        "classifier": classifier,
        "vector_store": vector_store,
        "feedback_store": feedback_store,
        "router": router,
        "code_executor": code_executor,
    }


def get_state():
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()
    if "display_messages" not in st.session_state:
        st.session_state.display_messages = []  # [{role, content, code, execution}]
    if "pending_feedback_query" not in st.session_state:
        st.session_state.pending_feedback_query = None
    return st.session_state


def extract_code_blocks(text: str):
    return CODE_BLOCK_RE.findall(text)


# --------------------------------------------------------------------------- #
# Sidebar — memory visualization + KB stats + controls
# --------------------------------------------------------------------------- #
def render_sidebar(backend):
    st.sidebar.title("🧠 Assistant State")

    st.sidebar.subheader("Conversation Memory")
    memory: ConversationMemory = st.session_state.memory
    st.sidebar.write(f"**Turns stored:** {len(memory.history)}")
    st.sidebar.write(f"**Preferences:** {memory.preferences_summary()}")

    with st.sidebar.expander("Raw memory (recent turns)"):
        for turn in memory.history[-10:]:
            tag = f" [{turn.intent}]" if turn.intent else ""
            st.markdown(f"**{turn.role}{tag}:** {turn.content[:200]}")

    st.sidebar.subheader("Knowledge Base (Chroma)")
    st.sidebar.write(f"**Chunks stored:** {backend['vector_store'].count()}")

    st.sidebar.divider()
    if st.sidebar.button("🗑️ Clear conversation"):
        memory.clear()
        st.session_state.display_messages = []
        st.session_state.pending_feedback_query = None
        st.rerun()

    st.sidebar.caption(
        "Explain-code requests bypass RAG entirely (direct LLM analysis). "
        "Generate-code requests retrieve from Chroma, pass a relevance "
        "check, then generate. Failed retrievals ask you to teach the "
        "assistant the correct solution."
    )


# --------------------------------------------------------------------------- #
# Chat message rendering (with Run button for code blocks)
# --------------------------------------------------------------------------- #
def render_message(msg, backend, idx):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        code_blocks = msg.get("code_blocks") or []
        for b_idx, code in enumerate(code_blocks):
            key = f"run_{idx}_{b_idx}"
            if st.button(f"▶️ Run code block {b_idx + 1}", key=key):
                with st.spinner("Executing code..."):
                    result = backend["code_executor"].run_python(code)
                st.session_state[f"exec_result_{idx}_{b_idx}"] = result

            result = st.session_state.get(f"exec_result_{idx}_{b_idx}")
            if result:
                if result.timed_out:
                    st.error(f"⏱️ Timed out after {settings.code_execution_timeout}s")
                elif result.success:
                    st.success("✅ Execution succeeded")
                else:
                    st.error(f"❌ Execution failed (exit code {result.return_code})")
                if result.stdout:
                    st.code(result.stdout, language="text")
                    st.caption("stdout")
                if result.stderr:
                    st.code(result.stderr, language="text")
                    st.caption("stderr")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    st.title("🧠 AI Coding Assistant")
    st.caption(
        "Intent-classified, RAG-augmented coding assistant — explains code "
        "directly via LLM, and generates code via Chroma retrieval + "
        "relevance-checked RAG, with continuous learning from your feedback."
    )

    if not settings.provider_api_key:
        st.warning(
            "No PROVIDER_API_KEY found. Copy `.env.example` to `.env` and add "
            "your key before chatting.",
            icon="⚠️",
        )

    backend = init_backend()
    state = get_state()
    memory: ConversationMemory = state.memory

    render_sidebar(backend)

    uploaded_file = st.file_uploader(
        "Optional: upload a code file to discuss / explain", type=None
    )
    uploaded_code = None
    if uploaded_file is not None:
        try:
            uploaded_code = uploaded_file.read().decode("utf-8", errors="ignore")
            with st.expander(f"📄 {uploaded_file.name}", expanded=False):
                st.code(uploaded_code, language=None)
        except Exception as e:
            st.error(f"Could not read file: {e}")

    # Replay history
    for idx, msg in enumerate(state.display_messages):
        render_message(msg, backend, idx)

    user_input = st.chat_input("Ask me to explain or generate code...")
    if not user_input:
        return

    # Fold uploaded file content into the query if present
    full_query = user_input
    if uploaded_code:
        full_query = f"{user_input}\n\n```\n{uploaded_code}\n```"

    # Display user turn immediately
    state.display_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ------------------------------------------------------------------- #
    # Case 1: We previously asked the user to supply a solution (feedback
    # learning loop). Treat this message as that solution.
    # ------------------------------------------------------------------- #
    if state.pending_feedback_query:
        original_query = state.pending_feedback_query
        with st.chat_message("assistant"):
            with st.spinner("Learning from your solution..."):
                backend["feedback_store"].store_user_solution(
                    original_query=original_query,
                    user_solution=full_query,
                )
            confirmation = (
                "Thanks! I've stored that solution in my knowledge base — "
                "I'll be able to use it for similar requests in the future."
            )
            st.markdown(confirmation)
        state.display_messages.append({"role": "assistant", "content": confirmation})
        memory.add_assistant_turn(confirmation)
        state.pending_feedback_query = None
        return

    # ------------------------------------------------------------------- #
    # Case 2: Normal flow — classify -> route -> pipeline
    # ------------------------------------------------------------------- #
    with st.spinner("Classifying intent..."):
        intent = backend["classifier"].classify(full_query)
        logger.info(f"Classified intent: {intent.value}")

    memory.add_user_turn(full_query, intent=intent.value)
    pipeline = backend["router"].get_pipeline(intent)
    history_messages = memory.as_llm_messages()[:-1]  # exclude the turn we just added (sent separately)
    mem_context = memory.preferences_summary()

    with st.chat_message("assistant"):
        badge = "📖 Explain Code (no RAG)" if intent == Intent.EXPLAIN_CODE else "⚙️ Generate Code (RAG)"
        st.caption(badge)

        if intent == Intent.EXPLAIN_CODE:
            placeholder = st.empty()
            full_text = ""
            logger.info("Streaming explain-code response...")
            for chunk in pipeline.stream(full_query, history_messages, mem_context):
                full_text += chunk
                placeholder.markdown(full_text + "▌")
            placeholder.markdown(full_text)

            code_blocks = extract_code_blocks(full_text)
            state.display_messages.append(
                {"role": "assistant", "content": full_text, "code_blocks": code_blocks}
            )
            memory.add_assistant_turn(full_text, code=code_blocks[0] if code_blocks else None)

        else:  # GENERATE_CODE
            placeholder = st.empty()
            full_text = ""
            not_relevant = False

            logger.info("Streaming generate-code response...")
            for event, payload in pipeline.stream(full_query, history_messages, mem_context):
                if event == "relevance":
                    st.caption(f"Relevance check: **{payload.value}**")
                elif event == "not_relevant":
                    not_relevant = True
                    full_text = payload
                    placeholder.markdown(full_text)
                elif event == "chunk":
                    full_text += payload
                    placeholder.markdown(full_text + "▌")
                elif event == "done":
                    placeholder.markdown(full_text)

            code_blocks = [] if not_relevant else extract_code_blocks(full_text)
            state.display_messages.append(
                {"role": "assistant", "content": full_text, "code_blocks": code_blocks}
            )
            memory.add_assistant_turn(full_text, code=code_blocks[0] if code_blocks else None)

            if not_relevant:
                state.pending_feedback_query = full_query
                st.info(
                    "💡 Reply with the correct solution/reference in your next "
                    "message and I'll store it in my knowledge base.",
                    icon="💡",
                )

    st.rerun()


if __name__ == "__main__":
    main()
