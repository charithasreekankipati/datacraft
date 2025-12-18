# app.py (Modified with Analyze Schema button and logic)

import streamlit as st
import os
from datetime import datetime
from databricks.sdk.runtime import dbutils
from agent import get_multi_agent  # LangGraph multi-agent
# from agent import AgentState
from agents.agent_state import AgentState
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

# -- ensure AgentState exists when needed --
def ensure_agent_context():
    if "agent_context" not in st.session_state:
        st.session_state["agent_context"] = AgentState(
            messages=[],
            next_node="supervisor",
            iteration_count=0,
            dfs=st.session_state.get("dfs", {}),
            df_heads=st.session_state.get("df_heads", {}),
            df_dtypes=st.session_state.get("df_dtypes", {}),
            dbfs_path=st.session_state.get("dbfs_path", ""),
        )

st.title("Datacraft Multi-Agent System")

# --- Left Pane: RAG scores + live AgentState --------------------------------
import pandas as pd

with st.sidebar:
    st.markdown("### 🔎 RAG Match Scores")

    ctx = st.session_state.get("agent_context")
    if not ctx:
        st.info("Upload data and run the mapper.")
    else:
        ctxd = ctx.dict() if hasattr(ctx, "dict") else dict(ctx)
        evidence = ctxd.get("rag_evidence", {})

        if not evidence:
            st.info("Run **RAG Mapper** to see scores.")
        else:
            df_names = sorted(evidence.keys())
            sel_df = st.selectbox("DataFrame", df_names, key="rag_df_sb")

            col_names = sorted(evidence[sel_df].keys())
            sel_col = st.selectbox("Column", col_names, key="rag_col_sb")

            pack = evidence[sel_df][sel_col]
            res_hits = pd.DataFrame(pack.get("resource_docs", []))
            col_hits = pd.DataFrame(pack.get("column_docs", []))

            if not res_hits.empty:
                st.caption("Resource candidates (helps choose table):")
                st.dataframe(res_hits[["resource_name","fhir_path","score","text"]], use_container_width=True)

            if not col_hits.empty:
                st.caption("Column candidates (helps choose field):")
                st.dataframe(col_hits[["resource_name","fhir_path","score","text"]], use_container_width=True)

    st.markdown("---")
    st.markdown("### 🧠 Agent State (live)")

    if ctx:
        # Small summary
        st.json({
            "dfs": list((ctxd.get("dfs") or {}).keys()),
            "mapping_rows": len(ctxd.get("mapping_rows") or []),
            "messages": len(ctxd.get("messages") or []),
            "next_node": ctxd.get("next_node"),
            "iteration_count": ctxd.get("iteration_count"),
            "llm_summaries": ctxd.get("llm_summaries"),
            "col_summaries": ctxd.get("col_summaries"),
            "rag_evidence": ctxd.get("rag_evidence")
        })
        # with st.expander("Full AgentState JSON"):
        #     st.json(ctxd)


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
    # st.title("🏠 Datacraft Agent Home")
    st.write("Welcome to the multi-agent data assistant.")

elif menu_choice == "Cleanup":
    st.title("\U0001F9F9 Cleanup")
    if st.button("Run Cleanup"):
        cleanup_volume()
        st.success("Cleanup completed.")

# Step 1: File Upload
with st.container():
    st.subheader("Step 1: File Upload")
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



# Step 2: map to canonical data model


# if st.button("Run RAG Mapper"):
#     if "agent_context" not in st.session_state:
#         st.warning("Please upload and load data first.")
#     else:
#         # Call the mapper node and update agent_context
#         mapper_node = st.session_state["rag_mapper_node"]
#         st.session_state["agent_context"] = mapper_node(st.session_state["agent_context"])
#         st.success("Mapping complete.")

#         # Get mappings from AgentState
#         ctx = st.session_state["agent_context"]
#         ctx_dict = ctx.dict() if hasattr(ctx, "dict") else dict(ctx)
#         mappings = ctx_dict.get("mapping_rows") or ctx_dict.get("fhir_mapping_rows") or []

#         # Show in table
#         if mappings:
#             st.dataframe(pd.DataFrame(mappings), use_container_width=True)
#         else:
#             st.info("No mappings found.")
with st.container():
    st.subheader("Step 2:Data Lake Design:")
    domain_choice = st.selectbox(
    "Select industry specific mapping standard",
    ["FHIR", "ACORD", "X12"],
    index=0
    )
    st.session_state["selected_standard"] = domain_choice.lower()

    from agents.rag_mapper_agent import get_rag_mapper_agent

    # if "rag_mapper_node" not in st.session_state:
    #     node, desc = get_rag_mapper_agent(standard=st.session_state["selected_standard"])
    #     st.session_state["rag_mapper_node"] = node

    node, _ = get_rag_mapper_agent(standard=st.session_state["selected_standard"])
    st.session_state["rag_mapper_node"] = node

    import pandas as pd
    with st.expander("Generate Bronze to Silver Mappings:", expanded=True):
        # if st.button("Generate Silver Mappings"):
        #     ensure_agent_context()
        #     if not st.session_state["agent_context"].dfs:
        #         st.warning("Please upload and load data first.")
        #     else:
        #         mapper_node = st.session_state["rag_mapper_node"]
        #         st.session_state["agent_context"] = mapper_node(st.session_state["agent_context"])
        #         st.success("Mapping complete.")

        #         # Show table
        #         ctx = st.session_state["agent_context"]
        #         ctx_dict = ctx.dict() if hasattr(ctx, "dict") else dict(ctx)
        #         mappings = ctx_dict.get("mapping_rows") or ctx_dict.get("fhir_mapping_rows") or []
        #         if mappings:
        #             st.dataframe(pd.DataFrame(mappings), use_container_width=True)
        #         else:
        #             st.info("No mappings found.")
        def generate_silver_mappings():
            ensure_agent_context()
            if not st.session_state["agent_context"].dfs:
                st.session_state["silver_mapping_warning"] = "Please upload and load data first."
                return

            mapper_node = st.session_state["rag_mapper_node"]
            st.session_state["agent_context"] = mapper_node(st.session_state["agent_context"])
            ctx = st.session_state["agent_context"]
            ctx_dict = ctx.dict() if hasattr(ctx, "dict") else dict(ctx)

            mappings = ctx_dict.get("mapping_rows") or ctx_dict.get("fhir_mapping_rows") or []
            st.session_state["silver_mappings_df"] = pd.DataFrame(mappings) if mappings else None
            st.session_state["silver_mapping_warning"] = None
            st.session_state["silver_mapping_success"] = "Mapping complete."

        # Button triggers the callback once; results live in session_state
        st.button("Generate Silver Mappings", on_click=generate_silver_mappings, key="btn_generate_silver")

        # Always render from state
        if st.session_state.get("silver_mapping_warning"):
            st.warning(st.session_state["silver_mapping_warning"])
        elif st.session_state.get("silver_mapping_success"):
            st.success(st.session_state["silver_mapping_success"])
            if st.session_state.get("silver_mappings_df") is not None:
                st.dataframe(st.session_state["silver_mappings_df"], use_container_width=True)
            else:
                st.info("No mappings found.")



# Step3: Dimensional Model
# --- Dimensional Modeling (SQL only) ---

# if st.button("Generate Dimensional Model (SQL)", key="dm_generate_sql"):
#     if "agent_context" not in st.session_state:
#         st.warning("Please upload/load data first.")
#     else:
#         view = "silver" if schema_choice.startswith("Silver") else "bronze"
#         node, _ = get_dimensional_modeling_agent(schema_view=view)

#         # Call the agent node
#         st.session_state["agent_context"] = node(st.session_state["agent_context"])

#         # Find the SQL message and display it
#         msgs = st.session_state["agent_context"].messages
#         last_sql = next(
#             (m for m in reversed(msgs)
#              if m.get("role") == "assistant" and m.get("name") == "Dimensional_Modeling_SQL"),
#             None
#         )
#         if last_sql and last_sql.get("content"):
#             st.code(last_sql["content"], language="sql")
#         else:
#             st.info("No SQL returned.")

with st.container():
    st.subheader("Step 3: Data Modeling")
    with st.expander("Generate Dimensional Model", expanded=True):
        from agents.dimensional_modeling_agent import get_dimensional_modeling_agent

        st.markdown("### Dimensional Modeling (SQL only)")

        schema_choice = st.selectbox(
            "Choose schema to model",
            ["Bronze (source)", "Silver (RAG mappings)"],
            index=0,
            key="dm_schema_choice"
        )
        if st.button("Generate Dimensional Model (SQL)", key="dm_generate_sql"):
            ensure_agent_context()
            if not st.session_state["agent_context"].dfs and not (
                getattr(st.session_state["agent_context"], "mapping_rows", []) or
                getattr(st.session_state["agent_context"], "fhir_mapping_rows", [])
            ):
                st.warning("Please upload data and/or run the RAG Mapper first.")
            else:
                view = "silver" if schema_choice.startswith("Silver") else "bronze"
                node, _ = get_dimensional_modeling_agent(schema_view=view)
                st.session_state["agent_context"] = node(st.session_state["agent_context"])

                msgs = st.session_state["agent_context"].messages
                last_sql = next(
                    (m for m in reversed(msgs)
                    if m.get("role") == "assistant" and m.get("name") == "Dimensional_Modeling_SQL"),
                    None
                )
                if last_sql and last_sql.get("content"):
                    st.code(last_sql["content"], language="sql")
                else:
                    st.info("No SQL returned.")


# Step3.2: render dimensionl model : start 

        import re
        from graphviz import Digraph

        # after you call the modeling node and display the SQL:
        ctx = st.session_state.get("agent_context")
        ddl = getattr(ctx, "modeling_sql", "") if ctx else ""


        if ddl:
            # Parse DDL
            tables = {}
            foreign_keys = []

            for match in re.finditer(r'CREATE TABLE (\w+)\s*\((.*?)\);', ddl, re.DOTALL | re.IGNORECASE):
                table_name = match.group(1)
                table_body = match.group(2)

                columns = []
                lines = [line.strip().rstrip(',') for line in table_body.splitlines() if line.strip()]

                for line in lines:
                    fk_match = re.match(
                        r'FOREIGN KEY\s*\((\w+)\)\s+REFERENCES\s+(\w+)\s*\((\w+)\)',
                        line, re.IGNORECASE
                    )
                    col_match = re.match(r'(\w+)\s+[A-Z]+(?:\s+[A-Z]+)*', line, re.IGNORECASE)

                    if fk_match:
                        fk_col, ref_table, ref_col = fk_match.groups()
                        foreign_keys.append((table_name, fk_col, ref_table, ref_col))
                    elif col_match and "FOREIGN KEY" not in line.upper():
                        col_name = col_match.group(1)
                        columns.append(col_name)

                tables[table_name] = columns

            # Build Graphviz ERD
            erd = Digraph("dimensional_model", format="png")
            erd.attr(rankdir="LR", compound="true")

            for table_name, cols in tables.items():
                with erd.subgraph(name=f"cluster_{table_name}") as cluster:
                    cluster.attr(label=f"{table_name}", style="filled", color="lightgray")
                    for col in cols:
                        cluster.node(f"{table_name}_{col}", label=col, shape="box")

            for src_table, src_col, ref_table, ref_col in foreign_keys:
                erd.edge(f"{src_table}_{src_col}", f"{ref_table}_{ref_col}", label=f"{src_col} → {ref_table}.{ref_col}")

            st.graphviz_chart(erd.source)
        else:
            st.info("No modeling SQL found yet. Generate the dimensional model first.")


# Step3.2: render dimensionl model : end

# New Button Section: Analyze Schema


with st.container():
    st.subheader("Step 4: Business KPIs")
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

# render_mermaid
# from agents.er_diagram_agent import get_er_diagram_agent

# def render_mermaid(mermaid_code: str):
#     """Render Mermaid diagram in Streamlit with maximize option"""
#     components.html(f"""
#     <style>
#         .mermaid-container {{
#             position: relative;
#         }}
#         .fullscreen-btn {{
#             position: absolute;
#             top: 10px;
#             right: 10px;
#             background-color: #4CAF50;
#             color: white;
#             border: none;
#             padding: 5px 10px;
#             cursor: pointer;
#             border-radius: 4px;
#             z-index: 1000;
#         }}
#         .fullscreen {{
#             position: fixed !important;
#             top: 0 !important;
#             left: 0 !important;
#             width: 100% !important;
#             height: 100% !important;
#             background: white;
#             z-index: 9999 !important;
#             overflow: auto;
#         }}
#     </style>

#     <div id="mermaidWrapper" class="mermaid-container">
#         <button class="fullscreen-btn" onclick="toggleFullscreen()">🔍 Maximize</button>
#         <div class="mermaid">
#             {mermaid_code}
#         </div>
#     </div>

#     <script type="module">
#       import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
#       mermaid.initialize({{ startOnLoad: true }});

#       function toggleFullscreen() {{
#           const wrapper = document.getElementById('mermaidWrapper');
#           wrapper.classList.toggle('fullscreen');
#       }}
#       window.toggleFullscreen = toggleFullscreen;
#     </script>
#     """, height=900, scrolling=True)

# # =====================
# # ER Diagram Section
# # =====================
# st.markdown("### Entity-Relationship Diagram")
# with st.expander("Generate ER Diagram from Uploaded Data", expanded=True):
#     if st.button("Generate ER Diagram"):
#         if "dfs" in st.session_state:
#             with st.spinner("Generating ER Diagram..."):
#                 try:
#                     mermaid_code = get_er_diagram_agent(st.session_state["dfs"])
#                     st.session_state["er_mermaid"] = mermaid_code
#                     st.success("ER Diagram generated successfully.")
#                 except Exception as e:
#                     st.error(f"Failed to generate ER diagram: {e}")
#         else:
#             st.warning("Please upload and load data files first.")

# # Show diagram if available
# if "er_mermaid" in st.session_state:
#     st.subheader("ER Diagram")
#     render_mermaid(st.session_state["er_mermaid"])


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
        # dfs=st.session_state["dfs"],
        dfs=st.session_state["df_heads"],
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
