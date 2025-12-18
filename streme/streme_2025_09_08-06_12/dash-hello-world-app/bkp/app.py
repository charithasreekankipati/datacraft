import streamlit as st
import os
from datetime import datetime
from databricks.sdk.runtime import dbutils
from utils.helpers import create_delta_tables
from agent import get_multi_agent  # Import your LangGraph multi-agent

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file is not None:
    # Save to local /tmp directory
    # Get current script's directory
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Target directory inside your project
    UPLOAD_DIR = os.path.join(current_dir, "uploaded_files")

    # Create the directory if it doesn't exist
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    # Save the uploaded file
    temp_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"File saved to: {temp_path}")

    st.success(f"File saved locally at: {temp_path}")
    st.session_state["local_temp_path"] = temp_path

    # dbfs starts here
    # Step 2: Compose target DBFS path with timestamped folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"upload_{timestamp}"
    dbfs_path = "dbfs:/Volumes/datacraft/default/data_uploads/"+folder
    dbfs_path_copy = "/Volumes/datacraft/default/data_uploads/"+folder

    
    st.text("trying to write to ")
    st.code(dbfs_path)
    # st.text("trying to create directory...")
    dbutils.fs.mkdirs(dbfs_path)
    # st.text("directory created..")
    
    dbfs_path = f"dbfs_path"

    # Step 3: Copy to DBFS
    # st.text("trying to copy to dbfs directory...")
    dbutils.fs.cp(f"file:{temp_path}", dbfs_path_copy)

    # Step 4: Store for downstream use
    st.success(f"File copied to DBFS: {dbfs_path}")
    st.session_state["dbfs_path"] = dbfs_path

    st.info("trying to create delta tables..")
    
    # result=dbutils.notebook.run("/Workspace/Users/pranpratim.gogoi@navikenz.com/databricks_apps/datacraft_2025_07_17-18_23/streamlit-data-app/utils/catalog_schema_creation",
    # timeout_seconds=300,
    # arguments={
    #     "folder_path":dbfs_path_copy,
    #     "target_schema":folder
    # }
    # )

    # not
    # running the job anymore 
    # not creating the delta tables#
    # from databricks.sdk import WorkspaceClient

    # # Initialize client (auto-loads from env or .databrickscfg)
    # w = WorkspaceClient()

    # # Replace with your actual Job ID
    # job_id = "418211060268557"
    # # Replace with actual parameters expected by your notebook
    # target_schema = "datacraft."+folder
    # notebook_params = {
    #     "folder_path": dbfs_path_copy,
    #     "target_schema": target_schema
    # }
    # # Submit run
    # run = w.jobs.run_now(
    #     job_id=job_id,
    #     notebook_params=notebook_params
    # )
    # print("Job submitted. Run ID:", run.run_id)
    # import time

    # while True:
    #     status = w.runs.get(run.run_id).state
    #     st.code(f"Status: {status.life_cycle_state} - {status.result_state}")
    #     if status.life_cycle_state in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
    #         break
    #     time.sleep(5)

    # User input for query
    question = st.text_input("Ask something about your uploaded data:")
    if question and st.button("Run Agent"):
        agent = get_multi_agent()

        initial_state = {
            "messages": [{"role": "user", "content": question}],
            "iteration_count": 0,
            "next_node": "supervisor"
        }

        with st.spinner("Thinking..."):
            result = agent.invoke(initial_state)
            answer = result["messages"][-1]["content"]
            st.success(answer)

    
