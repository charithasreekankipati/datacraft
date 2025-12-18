from agents.agent_state import AgentState  
from langchain_core.messages import AIMessage
from llm_provider import llm  

def bricks_code_agent_node(state: AgentState) -> AgentState:
    messages = state.messages or []

    if not messages or not messages[-1].get("content", "").strip():
        return state.copy(update={
            "messages": messages + [{
                "role": "assistant",
                "content": "No valid question received.",
                "name": "bricks_coder"
            }]
        })

    question = messages[-1]["content"]

    available_dfs = list(state.dfs.keys())
    mapping_rows = state.mapping_rows

    prompt = f"""
You are a databricks coding assistant. Answer the user's question using the following context.

Available DataFrames: {available_dfs}

Mapping for building Delta Lake in medallion architecture:
{mapping_rows}

Question:
{question}

Only return valid pyspark code in databricks specific syntax
"""

    answer = llm.invoke(prompt)

    return state.copy(update={
        "messages": messages + [{
            "role": "assistant",
            "content": str(answer),
            "name": "bricks_coder"
        }]
    })
    

def get_bricks_coder_agent():
    description = "This agent returns databricks specific pyspark code for building of delta lake based on source to target mapping provided"
    return bricks_code_agent_node, description
