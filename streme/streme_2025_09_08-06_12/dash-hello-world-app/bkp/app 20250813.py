# app.py (Modified with Analyze Schema button and logic)

import streamlit as st
import os
from datetime import datetime
from databricks.sdk.runtime import dbutils
from agent import get_multi_agent  # LangGraph multi-agent
from agent import AgentState
from chat_wrapper import LangGraphChatAgent
from mlflow.types.agent import ChatAgentMessage
import uuid
from utils.cleanup import cleanup_volume

# NEW: Import schema analyzer
from agents.analyze_schema_agent import run_schema_analysis_agent
from agents.analyze_schema_agent import run_kpi_generation_agent
from agents.resource_mapper_agent import run_resource_mapper_agent

import streamlit.components.v1 as components
import re


st.title("Datacraft Multi-Agent System")

if "log_messages" not in st.session_state:
    st.session_state.log_messages = []

from datetime import datetime

def log_message(msg: str):
    if "log_messages" not in st.session_state or not isinstance(st.session_state.log_messages, dict):
        st.session_state.log_messages = {}

    timestamp = datetime.now().strftime("%H:%M:%S")

    # Avoid duplicates by message content
    if msg not in st.session_state.log_messages.values():
        st.session_state.log_messages[timestamp] = msg


def show_log():
    if "log_messages" in st.session_state:
        with st.expander("📜 Log Messages"):
            for ts, msg in st.session_state.log_messages.items():
                st.markdown(f"`[{ts}]` {msg}")


menu_choice = st.sidebar.radio("Navigate", ["Home", "Cleanup"])

if menu_choice == "Home":
    st.title("🏠 Datacraft Agent Home")
    st.write("Welcome to the multi-agent data assistant.")

elif menu_choice == "Cleanup":
    st.title("\U0001F9F9 Cleanup")
    if st.button("Run Cleanup"):
        cleanup_volume()
        st.success("Cleanup completed.")

# Step 1: File Upload
uploaded_files = st.file_uploader(
    "Upload CSV or Excel files",
    type=["csv", "xlsx"],
    accept_multiple_files=True
)

if uploaded_files:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_DIR = os.path.join(current_dir, "uploaded_files")
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    all_dbfs_paths = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"upload_{timestamp}"
    dbfs_base_path = f"/Volumes/datacraft/default/data_uploads/{folder}"
    dbutils.fs.mkdirs(f"dbfs:{dbfs_base_path}")

    import glob
    for f in glob.glob("/tmp/*"):
        try:
            os.remove(f)
        except Exception as e:
            print(f"Error removing {f}: {e}")

    for uploaded_file in uploaded_files:
        local_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        if os.path.exists(local_path):
            os.remove(local_path)
        with open(local_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        log_message(f"File saved: {local_path}")

        dbfs_path = f"{dbfs_base_path}/{uploaded_file.name}"
        dbutils.fs.cp(f"file:{local_path}", dbfs_path)
        all_dbfs_paths.append(dbfs_path)

    st.session_state["dbfs_path"] = dbfs_base_path
    log_message(f"All files copied to DBFS: {dbfs_base_path}")

# Step 2.1: Load to DataFrames
from utils.pandas_tools import *
if "dbfs_path" in st.session_state:
    with st.spinner("Reading uploaded files into DataFrames..."):
        dfs = read_all_files_from_dbfs(st.session_state["dbfs_path"])
        st.session_state["dfs"] = dfs
        st.session_state["df_heads"] = get_dataframes_head(dfs, n=5)
        st.session_state["df_dtypes"] = get_dataframes_dtypes(dfs)

    log_message(f"{len(dfs)} file(s) loaded into memory.")

    for name, df_head in st.session_state["df_heads"].items():
        st.markdown(f"### `{name}` — Preview")
        st.dataframe(df_head)
        #st.markdown("**Column Types:**")
        #st.json(st.session_state["df_dtypes"][name])

# New Button Section: Analyze Schema
st.markdown("### Business KPI Suggestions")
with st.expander("Business Insights & KPI Suggestions", expanded=True):
    col1, col2 = st.columns([1, 4])
    with col1:
        pass
    with col2:
        st.markdown(
            "Start by detecting Business Domain<br>Then choose an area of interest within the domain to generate KPIs",
            unsafe_allow_html=True,
        )

    if st.button("Analyze Schema"):
        if "dfs" in st.session_state:
            with st.spinner("Analyzing schema with agent..."):
                try:
                    insights = run_schema_analysis_agent(st.session_state["dfs"])
                    st.session_state["schema_insights"] = insights

                    # Extract domain and areas from response
                    domain_line = [line for line in insights.splitlines() if line.startswith("Domain:")]
                    area_line = [line for line in insights.splitlines() if line.startswith("Areas:")]

                    if domain_line:
                        st.session_state["business_domain"] = domain_line[0].replace("Domain:", "").strip()

                    if area_line:
                        areas_str = area_line[0].replace("Areas:", "").strip()
                        st.session_state["area_options"] = [area.strip() for area in areas_str.split(",")]

                    st.success("Schema analysis complete.")
                except Exception as e:
                    st.error(f"Agent failed to analyze schema: {e}")
        else:
            st.warning("Please upload and load data files first.")

    # Display domain and dropdown if schema was analyzed
    if "business_domain" in st.session_state and "area_options" in st.session_state:
        st.markdown(f"**Detected Domain:** {st.session_state['business_domain']}")
        selected_area = st.selectbox("Select Area for KPI Suggestions", st.session_state["area_options"])

        if st.button("Generate KPIs for Selected Area"):
            with st.spinner(f"Generating KPIs for area: {selected_area}"):
                try:
                    kpi_output = run_kpi_generation_agent(
                        st.session_state["dfs"],
                        st.session_state["business_domain"],
                        selected_area
                    )
                    st.success("Top 10 KPIs (DAX Format):")
                    st.code(kpi_output)
                except Exception as e:
                    st.error(f"Failed to generate KPIs: {e}")

# Step 2: map to canonical data model
from langgraph.types import Command

# Step 2: map to canonical data model
if st.button("Run FHIR Resource Mapper"):
    if "agent_context" in st.session_state and st.session_state.agent_context.dfs:
        
        updated = run_resource_mapper_agent(st.session_state.agent_context)

        # Support both dict and class-style state
        interrupt_obj = updated.get("__interrupt__", None)
        interrupt_msg = interrupt_obj[0].value if interrupt_obj else None

        if interrupt_msg:
            st.session_state.agent_state = updated

            st.markdown("### Action Required: Review Auto-Generated Summaries")
            st.markdown(interrupt_msg)
            st.info("Summaries generated. Please review or modify them in the format shown below.")

            with st.form("summary_review_form"):
                revised_summaries = st.text_area(
                    "Edit the summaries below and submit:",
                    value=interrupt_msg,
                    height=300
                )
                submitted = st.form_submit_button("Submit Revisions")

                if submitted:
                    from langchain_core.messages import HumanMessage

                    revised_message = HumanMessage(content=revised_summaries)
                    new_context = st.session_state.agent_context.copy(update={
                        "messages": st.session_state.agent_context.messages + [revised_message]
                    })

                    resumed_state = run_resource_mapper_agent(new_context)

                    final_result = run_resource_mapper_agent(resumed_state)
                    st.session_state.agent_state = final_result

                    interrupt_again = (
                        final_result.get("__interrupt__") 
                        if isinstance(final_result, dict) else 
                        getattr(final_result, "__interrupt__", None)
                    )

                    if interrupt_again:
                        st.warning("Another review is required. Please check the revised suggestions.")
                        st.rerun()
                    else:
                        st.success("FHIR resource suggestions are ready.")
                        st.rerun()

        else:
            st.session_state.agent_state = updated
            st.success("FHIR resource suggestions are ready.")
            st.rerun()

    else:
        st.warning("Please upload and load data files before running the FHIR Resource Mapper.")


# Step 3: Render FHIR match results
if "agent_state" in st.session_state:
    agent_state = st.session_state.agent_state
    st.write("agent_state:",agent_state)
    st.write("FHIR Matches:",getattr(agent_state, "fhir_matches", None))
    fhir_matches = getattr(agent_state, "fhir_matches", None)

    if fhir_matches:
        updated_fhir_matches = {}

        for df_name, match_info in fhir_matches.items():
            st.subheader(f"File: `{df_name}`")
            st.markdown(f"**Summary:** {match_info['summary']}")

            options = [match["fhir_resource"] for match in match_info["matches"]]
            selected_resource = st.selectbox(
                f"Select FHIR resource for `{df_name}`",
                options,
                index=0 if match_info.get("selected") is None else options.index(match_info["selected"]),
                key=f"select_{df_name}"
            )

            updated_info = match_info.copy()
            updated_info["selected"] = selected_resource
            updated_fhir_matches[df_name] = updated_info

            with st.expander("Selected Resource Preview"):
                preview = next(
                    (m["preview"] for m in match_info["matches"]
                        if m["fhir_resource"] == selected_resource),
                    "No preview available"
                )
                st.markdown(preview)

        # Persist selection updates
        st.session_state.agent_state = agent_state.copy(update={
            "fhir_matches": updated_fhir_matches
        })

# render_mermaid
from agents.er_diagram_agent import get_er_diagram_agent

def render_mermaid(mermaid_code: str):
    """Render Mermaid diagram in Streamlit with maximize option"""
    components.html(f"""
    <style>
        .mermaid-container {{
            position: relative;
        }}
        .fullscreen-btn {{
            position: absolute;
            top: 10px;
            right: 10px;
            background-color: #4CAF50;
            color: white;
            border: none;
            padding: 5px 10px;
            cursor: pointer;
            border-radius: 4px;
            z-index: 1000;
        }}
        .fullscreen {{
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            width: 100% !important;
            height: 100% !important;
            background: white;
            z-index: 9999 !important;
            overflow: auto;
        }}
    </style>

    <div id="mermaidWrapper" class="mermaid-container">
        <button class="fullscreen-btn" onclick="toggleFullscreen()">🔍 Maximize</button>
        <div class="mermaid">
            {mermaid_code}
        </div>
    </div>

    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true }});

      function toggleFullscreen() {{
          const wrapper = document.getElementById('mermaidWrapper');
          wrapper.classList.toggle('fullscreen');
      }}
      window.toggleFullscreen = toggleFullscreen;
    </script>
    """, height=900, scrolling=True)

# =====================
# ER Diagram Section
# =====================
st.markdown("### Entity-Relationship Diagram")
with st.expander("Generate ER Diagram from Uploaded Data", expanded=True):
    if st.button("Generate ER Diagram"):
        if "dfs" in st.session_state:
            with st.spinner("Generating ER Diagram..."):
                try:
                    mermaid_code = get_er_diagram_agent(st.session_state["dfs"])
                    st.session_state["er_mermaid"] = mermaid_code
                    st.success("ER Diagram generated successfully.")
                except Exception as e:
                    st.error(f"Failed to generate ER diagram: {e}")
        else:
            st.warning("Please upload and load data files first.")

# Show diagram if available
if "er_mermaid" in st.session_state:
    st.subheader("ER Diagram")
    render_mermaid(st.session_state["er_mermaid"])


# Step 3: Chat-style conversation
st.markdown("## Chat with Datacraft Agent")

# Initialize message history if not yet present

if "chat_messages" not in st.session_state:
    intro_messages = [
        ChatAgentMessage(
            id=str(uuid.uuid4()),
            role="system",
            content=(
                "You are a multi-agent data assistant developed by Datacraft. "
                "You assist users with exploring and analyzing structured data uploaded from files. "
                "Use tools, collaborate with agents, and guide the user toward insights."
            )
        ),
        ChatAgentMessage(
            id=str(uuid.uuid4()),
            role="user",
            content="I have uploaded my dataset."
        ),
        ChatAgentMessage(
            id=str(uuid.uuid4()),
            role="assistant",
            content=f"File successfully received successfully" # at location {dbfs_path}. Ready to assist you with your data."
        )
    ]

    st.session_state.chat_messages = [msg.model_dump() for msg in intro_messages]


if "agent_context" not in st.session_state and "dfs" in st.session_state:
    st.session_state["agent_context"] = AgentState(
        dfs=st.session_state["dfs"],
        df_heads=st.session_state["df_heads"],
        df_dtypes=st.session_state["df_dtypes"],
        iteration_count=0,
        next_node="supervisor",
        messages=[
            ChatAgentMessage(**msg)
            for msg in st.session_state["chat_messages"]
        ],
        dbfs_path=st.session_state.get("dbfs_path", "No DBFS path available")
    )

# Set up ChatAgent with base state only once after file load
if "chat_agent" not in st.session_state and "dfs" in st.session_state:
    st.session_state.chat_agent = LangGraphChatAgent(
        base_state=st.session_state["agent_context"].dict()
    )


# Render chat history
for msg in st.session_state.chat_messages[1:]:  # Skip initial 'file_load'
    with st.chat_message(msg["role"]):
        if msg.get("name"):
            st.markdown(f"**{msg['name']}**: {msg['content']}")
        else:
            st.markdown(msg["content"])

# Accept new question input
if user_input := st.chat_input("Ask your agent..."):
    st.session_state.chat_messages.append({
        "id": str(uuid.uuid4()),
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Convert to ChatAgentMessage objects with id
    chat_messages = [
        ChatAgentMessage(
            id=msg.get("id", str(uuid.uuid4())),
            role=msg["role"],
            content=msg["content"],
            name=msg.get("name"),
        )
        for msg in st.session_state.chat_messages
    ]

    # with st.chat_message("assistant"):
    #     with st.spinner("Thinking..."):
    #         st.write("got chat messages:", chat_messages) # for debugging
    #         response = st.session_state.chat_agent.predict_stream(messages=chat_messages, 
    #                     context = st.session_state["agent_context"]
    #                     )

    #         if hasattr(response, "context") and isinstance(response.context, AgentState):
    #             st.session_state["agent_context"] = response.context

    #         assistant_responses = [
    #             msg.model_dump()
    #             for msg in response.messages
    #             if msg.role == "assistant"
    #             and msg.model_dump() not in st.session_state.chat_messages
    #         ]

    
    # existing_ids = {msg["id"] for msg in st.session_state.chat_messages}

    # assistant_responses = [
    #     msg for msg in response.messages
    #     if msg.role == "assistant" and msg.id not in existing_ids 
    #     # IMP avoid duplication in chat history
    # ]

    # for msg in assistant_responses:
    #     st.session_state.chat_messages.append(msg.model_dump())
    #     with st.chat_message("assistant"):
    #         st.markdown(f"**{getattr(msg, 'name', 'Assistant')}**: {msg.content}")

    from uuid import uuid4

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            st.write("Chat Messages Sent to Agent:", chat_messages)

            existing_ids = {msg["id"] for msg in st.session_state.chat_messages}
            full_response = []

            # Stream + display output
            for chunk in st.session_state.chat_agent.predict_stream(
                messages=chat_messages,
                context=st.session_state.get("agent_context")
            ):
                # Each `chunk` is a ChatAgentChunk
                msg = getattr(chunk, "delta", None)
                if not msg or msg.role != "assistant":
                    continue

                if not getattr(msg, "id", None):
                    msg.id = str(uuid4())

                if msg.id in existing_ids:
                    continue
                
                # Check for Mermaid or DDL
                content = msg.content
 
                if "```mermaid" in content:
                    st.markdown(f"**{getattr(msg, 'name', 'Assistant')}**:")
                    render_mermaid(render_mermaid(content))
                else:
                    st.markdown(f"**{getattr(msg, 'name', 'Assistant')}**: {content}")
                tables = {}
                if "CREATE TABLE" in content.upper():
                    pass
                    #tables = extract_tables_from_ddl(content)
                # st.markdown(f"**{getattr(msg, 'name', 'Assistant')}**: {msg.content}")
                st.session_state.chat_messages.append(msg.model_dump())
                full_response.append(msg)
                existing_ids.add(msg.id)
