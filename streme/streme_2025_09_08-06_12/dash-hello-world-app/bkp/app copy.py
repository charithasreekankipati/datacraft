import streamlit as st
import os
from datetime import datetime
from databricks.sdk.runtime import dbutils
from agent import get_multi_agent  # LangGraph multi-agent
from chat_wrapper import LangGraphChatAgent
from mlflow.types.agent import ChatAgentMessage


st.title("Datacraft Multi-Agent System")

# Step 1: File Upload
uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
if uploaded_file is not None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_DIR = os.path.join(current_dir, "uploaded_files")
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    temp_path = os.path.join(UPLOAD_DIR, uploaded_file.name)

    if os.path.exists(temp_path):
        os.remove(temp_path)

    import glob

    for f in glob.glob("/tmp/*"):
        try:
            os.remove(f)
        except Exception as e:
            print(f"Error removing {f}: {e}")

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"File saved locally: {temp_path}")
    st.session_state["local_temp_path"] = temp_path

    # Copy to DBFS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"upload_{timestamp}"
    dbfs_path = f"/Volumes/datacraft/default/data_uploads/{folder}"
    dbutils.fs.mkdirs(f"dbfs:{dbfs_path}")
    dbutils.fs.cp(f"file:{temp_path}", dbfs_path)
    st.session_state["dbfs_path"] = dbfs_path
    st.success(f"File copied to DBFS: {dbfs_path}")


# step:2: reading to dfs
from utils.pandas_tools import * 
if "dbfs_path" in st.session_state:
    with st.spinner("Reading uploaded files into DataFrames..."):
        dfs = read_all_files_from_dbfs(st.session_state["dbfs_path"])
        st.session_state["dfs"] = dfs
        st.session_state["df_heads"] = get_dataframes_head(dfs, n=5)
        st.session_state["df_dtypes"] = get_dataframes_dtypes(dfs)

    st.success(f"{len(dfs)} file(s) loaded into memory.")

    for name, df_head in st.session_state["df_heads"].items():
        st.markdown(f"### `{name}` — Preview")
        st.dataframe(df_head)

        st.markdown("**Column Types:**")
        st.json(st.session_state["df_dtypes"][name])

    initial_state = {
    "messages": [{"role": "user", "content": "file_load"}],
    "iteration_count": 0,
    "next_node": "supervisor",
    "domain": None,
    "area": None,
    "dfs": st.session_state["dfs"],
    "df_heads": st.session_state["df_heads"],
    "df_dtypes": st.session_state["df_dtypes"],
    }


# step:2: reading the files
# from utils.uc_sql_tool import create_all_tables_and_read

# HTTP_PATH = "/sql/1.0/warehouses/db1292020d4aa7ce"
# CATALOG_SCHEMA = "datacraft.default"

# if "dbfs_path" in st.session_state:
#     with st.spinner("Creating tables and loading data..."):
#         table_dfs = create_all_tables_and_read(
#             folder_path=st.session_state["dbfs_path"],
#             catalog_schema=CATALOG_SCHEMA,
#             http_path=HTTP_PATH
#         )
#         st.success(f"{len(table_dfs)} table(s) created and loaded.")
        
#         for name, df in table_dfs.items():
#             st.markdown(f"#### Preview: `{name}`")
#             st.dataframe(df)
#             st.divider()

#         st.session_state["dfs"] = table_dfs


# Step 2: Optional Context
# st.markdown("### Optional Business Context (for KPI Agent)")
# domain = st.text_input("Business Domain (optional, leave blank to auto-infer)", value="")
# area = st.text_input("Focus Area (optional, leave blank to auto-suggest)", value="")
# schema_text = st.text_area("Schema or table structure (optional)", height=150)

# Step 3: Question for Agents
# st.markdown("### Ask a Question")
# question = st.text_input("What do you want to ask the multi-agent system?")

# Step 3: Chat-style conversation

chat_agent = LangGraphChatAgent(base_state={
    "dfs": st.session_state.get("dfs", {}),
    "df_heads": st.session_state.get("df_heads", {}),
    "df_dtypes": st.session_state.get("df_dtypes", {}),
    "iteration_count": 0,
    "next_node": "supervisor",
})


st.markdown("## Chat with Datacraft Agent")

# agent = get_multi_agent()

# Initialize message history if not yet present
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [{"role": "user", "content": "file_load"}]
    st.session_state.initial_state = {
        "messages": st.session_state.chat_messages.copy(),
        "iteration_count": 0,
        "next_node": "supervisor",
        "domain": None,
        "area": None,
        "dfs": st.session_state.get("dfs", {}),
        "df_heads": st.session_state.get("df_heads", {}),
        "df_dtypes": st.session_state.get("df_dtypes", {})
    }

# Render chat history
for msg in st.session_state.chat_messages[1:]:  # Skip file_load
    with st.chat_message(msg["role"]):
        if msg.get("name"):
            st.markdown(f"**{msg['name']}**: {msg['content']}")
        else:
            st.markdown(msg["content"])

# Accept new question input
if user_input := st.chat_input("Ask your agent..."):
    # Append user message to state
    st.session_state.chat_messages.append({"role": "user", "content": user_input})

    # Build question_state from previous + new message
    question_state = {
        **st.session_state.initial_state,
        "messages": st.session_state.chat_messages.copy()
    }

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.invoke(question_state)

            # Extract all assistant messages generated in this response
            assistant_responses = [
                msg for msg in result["messages"]
                if isinstance(msg, dict)
                and msg.get("role") == "assistant"
                and msg not in st.session_state.chat_messages  # new messages only
            ]

            # Display and store all new assistant messages
    for msg in assistant_responses:
        with st.chat_message("assistant"):
            st.markdown(f"**{msg.get('name', 'Assistant')}**: {msg['content']}")
        st.session_state.chat_messages.append(msg)



# if question and st.button("Run Agent"):
#     agent = get_multi_agent()

#     # Step 4: Prepare Initial State
#     # initial_state = {
#     #     "messages": [{"role": "user", "content": question}],
#     #     "iteration_count": 0,
#     #     "next_node": "supervisor",
#     #     "domain": domain.strip() or None,
#     #     "area": area.strip() or None,
#     #     "schema": schema_text.strip() or question  # fallback to question
#     # }

#     question_state = {
#     **initial_state,
#     "messages": initial_state["messages"] + [{"role": "user", "content": question}]
#     }

#     with st.spinner("Thinking..."):
#         result = agent.invoke(question_state)
#         # final_answer = result["messages"][-1] #["content"]
#         # st.success(final_answer)
#         assistant_messages = [
#             msg for msg in result["messages"]
#             if isinstance(msg, dict) and msg.get("role") == "assistant"
#         ]

#         st.markdown("## Assistant Responses")
#         for msg in assistant_messages:
#             name = msg.get("name", "Unknown")
#             st.markdown(f"### 🔹 {name}")
#             st.code(msg["content"])



#         # stream for debug
#         # with st.spinner("Streaming output..."):
#         #     response_gen = agent.stream(initial_state)
#         #     for step in response_gen:
#         #         messages = step.get("messages", [])
#         #         if messages:
#         #             msg = messages[-1]
#         #             st.markdown(f"**{msg.get('name', 'Agent')}**: {msg['content']}")
#         #         else:
#         #             st.info("No messages in this step.")



#         # Display inferred domain and suggested areas (if available)
#         inferred_domain = result.get("domain")
#         suggested_areas = result.get("suggested_areas")

#         if inferred_domain:
#             st.info(f"**Inferred Domain:** {inferred_domain}")

#         if suggested_areas:
#             st.markdown("**Suggested Focus Areas:**")
#             st.write(suggested_areas)
