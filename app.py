"""
AI Data Analytics & Coding Assistant — Streamlit App

Integrates with FastAPI backend server to provide:
1. Natural Language Data Analytics (Text & Voice in English/Arabic) against SQLite databases & CSVs.
2. AI Coding Assistant (Intent Classification -> Explain / Generate Code via RAG).
3. Sidebar CSV Dataset Upload & Database Schema Inspector.
4. Voice Recording & Saved Audio Records Management.
5. Code Execution Runner & Memory Management.
"""

import io
import re
import requests
import pandas as pd
import streamlit as st
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

# --------------------------------------------------------------------------- #
# Page Configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="AI Data & Coding Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


# --------------------------------------------------------------------------- #
# Session State Initialization
# --------------------------------------------------------------------------- #
def init_session_state():
    if "api_url" not in st.session_state:
        st.session_state.api_url = "http://127.0.0.1:8000"
    if "display_messages" not in st.session_state:
        st.session_state.display_messages = []
    if "db_history" not in st.session_state:
        st.session_state.db_history = []
    if "pending_feedback_query" not in st.session_state:
        st.session_state.pending_feedback_query = None


# --------------------------------------------------------------------------- #
# FastAPI Backend Client Helpers
# --------------------------------------------------------------------------- #
def check_backend_health(api_url: str) -> Dict[str, Any]:
    """Check if FastAPI backend is online."""
    try:
        resp = requests.get(f"{api_url}/", timeout=3)
        if resp.status_code == 200:
            return {"online": True, "data": resp.json()}
    except Exception as e:
        return {"online": False, "error": str(e)}
    return {"online": False, "error": "Non-200 status code"}


def upload_dataset(api_url: str, file_bytes: bytes, filename: str, table_name: Optional[str] = None) -> Dict[str, Any]:
    """Upload a CSV dataset file to FastAPI backend for SQLite ingestion."""
    url = f"{api_url}/api/analysis/upload-dataset"
    files = {"file": (filename, file_bytes, "text/csv")}
    data = {}
    if table_name and table_name.strip():
        data["table_name"] = table_name.strip()
    resp = requests.post(url, files=files, data=data, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_db_schema(api_url: str) -> Dict[str, Any]:
    """Fetch database schema details from backend."""
    url = f"{api_url}/api/analysis/tables"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def query_data_by_text(api_url: str, query_text: str) -> Dict[str, Any]:
    """Execute natural language text query against backend database."""
    url = f"{api_url}/api/analysis/query-text"
    resp = requests.post(url, json={"query": query_text}, timeout=45)
    resp.raise_for_status()
    return resp.json()


def query_data_by_voice(api_url: str, audio_bytes: bytes, filename: str, correct_transcription: bool = True) -> Dict[str, Any]:
    """Execute voice natural language query against backend database."""
    url = f"{api_url}/api/analysis/query-voice"
    files = {"file": (filename, audio_bytes, "audio/wav")}
    data = {"correct_transcription": str(correct_transcription).lower()}
    resp = requests.post(url, files=files, data=data, timeout=60)
    resp.raise_for_status()
    return resp.json()


def send_assistant_chat(api_url: str, query: str, code_context: Optional[str] = None) -> Dict[str, Any]:
    """Send query to AI Coding Assistant backend endpoint."""
    url = f"{api_url}/api/assistant/chat"
    payload = {"query": query}
    if code_context:
        payload["code_context"] = code_context
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


def send_assistant_feedback(api_url: str, original_query: str, user_solution: str) -> Dict[str, Any]:
    """Submit user solution feedback to Assistant feedback endpoint."""
    url = f"{api_url}/api/assistant/feedback"
    payload = {"original_query": original_query, "user_solution": user_solution}
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def run_code_execution(api_url: str, code_str: str) -> Dict[str, Any]:
    """Execute Python code snippet via backend code runner endpoint."""
    url = f"{api_url}/api/code/execute"
    resp = requests.post(url, json={"code": code_str}, timeout=20)
    resp.raise_for_status()
    return resp.json()


def list_saved_audio_files(api_url: str) -> List[Dict[str, Any]]:
    """List all saved voice recordings from backend."""
    url = f"{api_url}/api/voice/saved-files"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def delete_saved_audio_file(api_url: str, file_name: str) -> Dict[str, Any]:
    """Delete a saved voice recording on backend."""
    url = f"{api_url}/api/voice/saved-files/{file_name}"
    resp = requests.delete(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def get_knowledge_stats(api_url: str) -> Dict[str, Any]:
    """Get vector store chunk stats from backend."""
    url = f"{api_url}/api/knowledge/stats"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def clear_backend_memory(api_url: str) -> Dict[str, Any]:
    """Clear backend conversation memory."""
    url = f"{api_url}/api/memory/clear"
    resp = requests.post(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------- #
# Sidebar Component — Controls, Dataset Ingestion & Database Operations
# --------------------------------------------------------------------------- #
def render_sidebar():
    st.sidebar.title("🧠 System & DB Controls")

    # 1. Backend Connection & Health
    st.sidebar.subheader("🔌 Backend Connection")
    api_url = st.sidebar.text_input("FastAPI Server URL", value=st.session_state.api_url)
    st.session_state.api_url = api_url.rstrip("/")

    health = check_backend_health(st.session_state.api_url)
    if health["online"]:
        st.sidebar.success(f"🟢 Connected ({health['data'].get('service', 'FastAPI')})")
    else:
        st.sidebar.error(f"🔴 Offline: {health.get('error', 'Cannot connect')}")
        st.sidebar.caption("Make sure FastAPI is running (`python main.py` or `uvicorn main:app --reload`).")

    st.sidebar.divider()

    # 2. Database Operations & CSV Ingestion
    st.sidebar.subheader("📁 CSV Dataset Upload & Database Ingestion")
    csv_file = st.sidebar.file_uploader("Upload CSV File to Database", type=["csv"], key="sidebar_csv")
    custom_table_name = st.sidebar.text_input("Table Name (optional)", placeholder="e.g. sales_2024")

    if csv_file is not None:
        if st.sidebar.button("📥 Import CSV to SQLite", type="primary"):
            if not health["online"]:
                st.sidebar.error("FastAPI backend is offline!")
            else:
                with st.sidebar.spinner("Uploading and importing dataset..."):
                    try:
                        res = upload_dataset(
                            st.session_state.api_url,
                            csv_file.getvalue(),
                            csv_file.name,
                            custom_table_name
                        )
                        st.sidebar.success(f"✅ {res.get('message')}")
                        st.rerun()
                    except Exception as err:
                        st.sidebar.error(f"Import failed: {err}")

    # 3. Database Schema & Tables Inspector
    st.sidebar.subheader("🗄️ SQLite Database Tables & Schema")
    if health["online"]:
        try:
            schema_data = get_db_schema(st.session_state.api_url)
            raw_schema = schema_data.get("schema", "")
            with st.sidebar.expander("View Active DB Schema", expanded=False):
                st.text(raw_schema if raw_schema else "No tables found.")
        except Exception as e:
            st.sidebar.warning(f"Could not load schema: {e}")
    else:
        st.sidebar.info("Connect to backend to view database schema.")

    st.sidebar.divider()

    # 4. Saved Voice Recordings Manager
    st.sidebar.subheader("🎙️ Saved Audio Files")
    if health["online"]:
        try:
            saved_files = list_saved_audio_files(st.session_state.api_url)
            if not saved_files:
                st.sidebar.caption("No audio files saved in `data/audio_records`.")
            else:
                st.sidebar.write(f"**Total recordings:** {len(saved_files)}")
                for f_info in saved_files:
                    with st.sidebar.expander(f"🎵 {f_info['name']}"):
                        st.caption(f"**Size:** {f_info['size_bytes']} B")
                        st.caption(f"**Modified:** {f_info['modified_at']}")
                        if st.button("🗑️ Delete", key=f"del_file_{f_info['name']}"):
                            try:
                                delete_saved_audio_file(st.session_state.api_url, f_info["name"])
                                st.toast(f"Deleted {f_info['name']}")
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"Delete failed: {del_err}")
        except Exception as err:
            st.sidebar.caption(f"Failed to fetch saved audio files: {err}")

    st.sidebar.divider()

    # 5. Knowledge Base & Memory Stats
    st.sidebar.subheader("🧠 Assistant Memory & RAG Stats")
    if health["online"]:
        try:
            k_stats = get_knowledge_stats(st.session_state.api_url)
            st.sidebar.write(f"**Chroma RAG Chunks:** {k_stats.get('total_chunks', 0)}")
        except Exception:
            pass

    if st.sidebar.button("🗑️ Clear Conversation Memory"):
        if health["online"]:
            try:
                clear_backend_memory(st.session_state.api_url)
                st.session_state.display_messages = []
                st.session_state.db_history = []
                st.session_state.pending_feedback_query = None
                st.sidebar.success("Memory cleared!")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Clear failed: {e}")
        else:
            st.session_state.display_messages = []
            st.session_state.db_history = []
            st.rerun()


# --------------------------------------------------------------------------- #
# Main Layout — Dual Mode Interface (Data Analytics vs AI Coding Assistant)
# --------------------------------------------------------------------------- #
def main():
    init_session_state()
    render_sidebar()

    st.title("🧠 Voice & Text AI Assistant System")
    st.caption(
        "Powered by FastAPI backend. Query SQLite databases with English/Arabic natural language (text or voice), "
        "manage CSV datasets, or chat with the RAG-augmented AI Coding Assistant."
    )

    # Check backend health warning banner if offline
    health = check_backend_health(st.session_state.api_url)
    if not health["online"]:
        st.warning(
            "⚠️ **FastAPI Backend Offline**: Please launch `main.py` using `python main.py` or "
            "`uvicorn main:app --reload --port 8000` to enable full database querying, voice processing, and AI assistant capabilities.",
            icon="⚠️"
        )

    # Top Tabs for Interaction Modes
    tab_db, tab_assistant = st.tabs([
        "📊 Database & CSV Data Analytics (Text / Voice)",
        "💬 AI Coding Assistant (Explain / Generate Code)"
    ])

    # ----------------------------------------------------------------------- #
    # TAB 1: Database & CSV Data Analytics (Text / Voice)
    # ----------------------------------------------------------------------- #
    with tab_db:
        st.subheader("📊 Natural Language Database Query (SQLite & CSVs)")
        st.markdown(
            "Ask questions about your ingested CSV datasets or SQLite tables in **English** or **Arabic** "
            "using text or voice input!"
        )

        input_type = st.radio(
            "Select Query Mode:",
            options=["⌨️ Natural Language Text Query", "🎤 Voice Audio Query"],
            horizontal=True,
            key="db_input_type"
        )

        db_query_text = None
        voice_audio_bytes = None
        voice_filename = "voice_query.wav"

        if input_type == "⌨️ Natural Language Text Query":
            db_query_text = st.text_input(
                "Enter your database query (English or Arabic):",
                placeholder="e.g. What are the top 5 products by sales? or عرض أحدث المبيعات",
                key="db_text_input"
            )
            submit_db_text = st.button("🚀 Execute Text Query", type="primary", key="btn_db_text")

        else:  # Voice Query Mode
            has_audio_input = hasattr(st, "audio_input")
            if has_audio_input:
                recorded_voice = st.audio_input("Record your query via microphone:", key="mic_db_query")
                if recorded_voice is not None:
                    voice_audio_bytes = recorded_voice.getvalue()
            else:
                st.info("Upload an audio file containing your voice query:")
                uploaded_voice = st.file_uploader(
                    "Upload Voice Audio File",
                    type=["wav", "mp3", "m4a", "ogg", "webm", "flac"],
                    key="voice_file_db"
                )
                if uploaded_voice is not None:
                    voice_audio_bytes = uploaded_voice.getvalue()
                    voice_filename = uploaded_voice.name

            correct_transcription = st.checkbox("Correct transcription with LLM", value=True)
            submit_db_voice = st.button("🎤 Execute Voice Query", type="primary", key="btn_db_voice")

        # Handle DB Query Execution
        query_to_process = None
        is_voice = False

        if input_type == "⌨️ Natural Language Text Query" and 'submit_db_text' in locals() and submit_db_text:
            if not db_query_text or not db_query_text.strip():
                st.warning("Please enter a query string.")
            else:
                query_to_process = db_query_text.strip()

        elif input_type == "🎤 Voice Audio Query" and 'submit_db_voice' in locals() and submit_db_voice:
            if not voice_audio_bytes:
                st.warning("Please record or upload audio first.")
            else:
                is_voice = True

        # Run Backend DB Analytics Query
        if (query_to_process or is_voice) and health["online"]:
            with st.spinner("Processing natural language database query..."):
                try:
                    if is_voice:
                        res = query_data_by_voice(
                            st.session_state.api_url,
                            voice_audio_bytes,
                            voice_filename,
                            correct_transcription=correct_transcription
                        )
                    else:
                        res = query_data_by_text(
                            st.session_state.api_url,
                            query_to_process
                        )
                    st.session_state.db_history.append(res)
                except Exception as err:
                    st.error(f"Database Query Failed: {err}")

        # Render Database Query Results
        if st.session_state.db_history:
            st.divider()
            st.subheader("📋 Query Results & Insights")
            for idx, res in enumerate(reversed(st.session_state.db_history)):
                with st.expander(f"Query: '{res.get('user_query', '')}'", expanded=(idx == 0)):
                    if res.get("transcription"):
                        st.info(f"🎙️ **Voice Transcript:** {res.get('transcription')}")

                    st.markdown(f"**Query:** {res.get('user_query')}")
                    
                    if res.get("generated_sql"):
                        st.caption("Generated SQLite SQL Query:")
                        st.code(res.get("generated_sql"), language="sql")

                    if res.get("success"):
                        st.success(f"✅ Executed successfully ({res.get('row_count', 0)} rows returned)")
                        cols = res.get("columns", [])
                        rows = res.get("rows", [])

                        if rows and cols:
                            df = pd.DataFrame(rows, columns=cols)
                            st.dataframe(df, use_container_width=True)

                            # Quick visualization check
                            num_cols = df.select_dtypes(include=["number", "float", "int"]).columns.tolist()
                            if len(num_cols) >= 1 and len(df) > 1:
                                with st.expander("📊 Quick Data Visualization", expanded=False):
                                    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
                                    if cat_cols:
                                        st.bar_chart(df.set_index(cat_cols[0])[num_cols[0]])
                                    else:
                                        st.bar_chart(df[num_cols[0]])
                        else:
                            st.info("No rows returned for this query.")

                        if res.get("explanation"):
                            st.markdown("### 💡 Analysis & Insights")
                            st.markdown(res.get("explanation"))
                    else:
                        st.error(f"❌ SQL Execution Error: {res.get('error')}")

    # ----------------------------------------------------------------------- #
    # TAB 2: AI Coding Assistant (Explain / Generate Code)
    # ----------------------------------------------------------------------- #
    with tab_assistant:
        st.subheader("💬 AI Coding Assistant")
        st.caption("Classifies intent -> Explains code directly, or generates code using Chroma RAG + relevance guardrails.")

        # Optional Code File Upload to discuss
        code_file = st.file_uploader("Optional: Upload a code file to analyze/discuss", type=None, key="assistant_code_file")
        code_context = None
        if code_file is not None:
            try:
                code_context = code_file.read().decode("utf-8", errors="ignore")
                with st.expander(f"📄 Attached Context: {code_file.name}", expanded=False):
                    st.code(code_context, language=None)
            except Exception as e:
                st.error(f"Could not read code file: {e}")

        # Render Chat Messages
        for idx, msg in enumerate(st.session_state.display_messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
                # Render code execution buttons if code blocks present
                code_blocks = msg.get("code_blocks") or []
                for b_idx, code_snippet in enumerate(code_blocks):
                    btn_key = f"exec_btn_{idx}_{b_idx}"
                    if st.button(f"▶️ Run Python Code Block {b_idx + 1}", key=btn_key):
                        if not health["online"]:
                            st.error("FastAPI backend is offline!")
                        else:
                            with st.spinner("Executing Python code via backend..."):
                                try:
                                    exec_res = run_code_execution(st.session_state.api_url, code_snippet)
                                    st.session_state[f"exec_res_{idx}_{b_idx}"] = exec_res
                                except Exception as err:
                                    st.error(f"Execution API call failed: {err}")

                    res_data = st.session_state.get(f"exec_res_{idx}_{b_idx}")
                    if res_data:
                        if res_data.get("timed_out"):
                            st.error("⏱️ Execution timed out")
                        elif res_data.get("success"):
                            st.success("✅ Execution Succeeded")
                        else:
                            st.error(f"❌ Execution Failed (exit code {res_data.get('return_code')})")

                        if res_data.get("stdout"):
                            st.caption("stdout:")
                            st.code(res_data.get("stdout"), language="text")
                        if res_data.get("stderr"):
                            st.caption("stderr:")
                            st.code(res_data.get("stderr"), language="text")

        # User Chat Input
        user_input = st.chat_input("Ask me to explain code, write a script, or solve a problem...")
        if user_input:
            if not health["online"]:
                st.error("FastAPI backend is offline! Please start main.py first.")
                return

            st.session_state.display_messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            # Case 1: Learning Feedback Loop
            if st.session_state.pending_feedback_query:
                original_query = st.session_state.pending_feedback_query
                with st.chat_message("assistant"):
                    with st.spinner("Learning solution into Chroma knowledge base..."):
                        try:
                            fb_res = send_assistant_feedback(
                                st.session_state.api_url,
                                original_query=original_query,
                                user_solution=user_input
                            )
                            reply = f"Thanks! {fb_res.get('message', 'Stored solution in Chroma KB.')}"
                            st.markdown(reply)
                            st.session_state.display_messages.append({"role": "assistant", "content": reply})
                            st.session_state.pending_feedback_query = None
                        except Exception as err:
                            st.error(f"Feedback submission failed: {err}")
                st.rerun()

            # Case 2: Standard Assistant Flow
            with st.chat_message("assistant"):
                with st.spinner("Querying AI Coding Assistant backend..."):
                    try:
                        chat_res = send_assistant_chat(
                            st.session_state.api_url,
                            query=user_input,
                            code_context=code_context
                        )

                        intent = chat_res.get("intent", "UNKNOWN")
                        badge = "📖 Explain Code (no RAG)" if intent == "EXPLAIN_CODE" else "⚙️ Generate Code (RAG)"
                        st.caption(f"Intent: **{intent}** | {badge}")

                        answer_text = chat_res.get("content", "")
                        code_blocks = chat_res.get("code_blocks", [])
                        needs_feedback = chat_res.get("needs_feedback", False)

                        st.markdown(answer_text)

                        st.session_state.display_messages.append({
                            "role": "assistant",
                            "content": answer_text,
                            "code_blocks": code_blocks
                        })

                        if needs_feedback:
                            st.session_state.pending_feedback_query = user_input
                            st.info(
                                "💡 I could not find a relevant solution in my knowledge base. "
                                "Please reply with the correct solution in your next message, and I'll save it into my knowledge base!",
                                icon="💡"
                            )

                    except Exception as err:
                        st.error(f"Assistant Query Failed: {err}")
            st.rerun()


if __name__ == "__main__":
    main()
