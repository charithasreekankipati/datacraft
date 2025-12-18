from typing import Literal, Dict
from langgraph.types import interrupt, Command
from agents.agent_state import AgentState
from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph
from databricks_langchain.vectorstores import DatabricksVectorSearch
from llm_provider import llm
import pandas as pd
import os
from databricks.sdk.core import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# cfg = Config()


os.environ["DATABRICKS_TOKEN"] = dbutils.secrets.get(
    scope="my-app-secrets",
    key="databricks_token"
)

os.environ["DATABRICKS_HOST"] = "https://dbc-7bb63daf-94f7.cloud.databricks.com"
# os.environ["DATABRICKS_HOST"] = cfg.host
# os.environ["DATABRICKS_CLIENT_ID"] = cfg.client_id
# os.environ["DATABRICKS_CLIENT_SECRET"]=cfg.client_secret
# os.environ["DATABRICKS_WAREHOUSE_ID"] = cfg.warehouse_id

resource_retriever = DatabricksVectorSearch(
    index_name="datacraft.default.cdm_fhir_resource"
)


def generate_llm_summaries(state: AgentState) -> AgentState:
    if not state.dfs:
        return state.copy(update={
            "messages": state.messages + [AIMessage(content="No DataFrames available in state.", name="QnA")]
        })
    summaries = []
    for df_name, df in state.dfs.items():
        sample_rows = df.head(3).to_dict(orient="records")
        schema = list(df.columns)
        summaries.append(f"DataFrame: {df_name}\nSchema: {schema}\nSamples: {sample_rows}")
    full_context = "\n\n".join(summaries)
    prompt = f"""
You are a data analyst.
Given the following DataFrames with schema and sample rows, write a one-line summary for each.

{full_context}

Format response as:
- df_name: summary
"""
    response = llm.invoke(prompt)
    raw_content = str(response.content.strip())
    new_state = state.copy(update={"llm_summaries": raw_content})
    return new_state

def human_approval(state: AgentState, is_approved: bool = None) -> Command[Literal["fhir_match", "summarize"]]:
    if is_approved is None:
        # First run: pause and ask for approval
        return interrupt({
            "question": "Do you approve these auto-generated summaries?",
            "summaries": state.llm_summaries
        })
    # On resume, branch based on approval
    if is_approved:
        return Command(goto="fhir_match")
    else:
        return Command(goto="summarize")

def run_fhir_mapping(state: AgentState) -> AgentState:
    summaries = getattr(state, "llm_summaries", None)
    if not summaries:
        raise ValueError("No LLM summaries found in state. Run summary step first.")
    # Parse summaries
    df_insights = {}
    for line in summaries.splitlines():
        if line.startswith("- "):
            try:
                key, val = line[2:].split(":", 1)
                df_insights[key.strip()] = val.strip()
            except Exception:
                continue
    # FHIR resource matching
    fhir_matches = {}
    for df_name, summary in df_insights.items():
        results = resource_retriever.similarity_search_with_score(summary, k=5)
        match_list = [
            {
                "fhir_resource": doc.metadata.get("fhir_path", "Unknown"),
                "score": score,
                "preview": doc.page_content[:200]
            }
            for doc, score in results
        ]
        fhir_matches[df_name] = {
            "summary": summary,
            "matches": match_list,
            "selected": None
        }
    return state.copy(update={
        "fhir_matches": fhir_matches,
        "messages": state.messages + [AIMessage(content="FHIR resource suggestions complete.", name="ResourceMapper")]
    })
    
def get_resource_mapper_agent():
    workflow = StateGraph(AgentState)
    workflow.add_node("summarize", generate_llm_summaries)
    workflow.add_node("fhir_match", run_fhir_mapping)
    workflow.add_node("human_approval", human_approval)
    workflow.set_entry_point("summarize")
    workflow.add_edge("summarize", "human_approval")
    # No condition here! Command will control where to go.
    workflow.add_edge("human_approval", "fhir_match")
    workflow.add_edge("human_approval", "summarize")
    workflow.add_edge("fhir_match", END)
    return workflow.compile()


def run_resource_mapper_agent(state: AgentState, is_resume=False, resume_input=None, config=None):
    graph = get_resource_mapper_agent()
    if is_resume:
        # Pass the approval as input to the interrupt node
        return graph.invoke(Command(resume=True, input=resume_input), config=config)
    else:
        return graph.invoke(state, config=config)

