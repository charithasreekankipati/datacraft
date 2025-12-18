from agents.agent_state import AgentState
from langchain_core.prompts import PromptTemplate
from llm_provider import llm
import re

# Prompt to generate PySpark DQ code
dq_pyspark_prompt = PromptTemplate(
    input_variables=["metadata"],
    template="""
You are a PySpark data quality engineer.

Generate PySpark code for data quality checks using only the following metadata.

Metadata:
{metadata}

Instructions:
- For each DataFrame, generate a function named dq_check_<table_name>()
- Assume each table is a PySpark DataFrame named df_<table_name>
- Implement these checks:
    - Completeness: Check for nulls in each column
    - Uniqueness: Check for duplicates
    - Basic type checks: Check if numeric/date columns have invalid values
- Return ONLY executable PySpark code.
- DO NOT include any markdown formatting, explanations, or print statements.
- DO NOT include triple backticks.
"""
)

def sanitize_name(name: str) -> str:
    return re.sub(r'\W|^(?=\d)', '_', name)

def clean_llm_code_response(raw_text: str) -> str:
    """Remove markdown fences like ```python ... ``` if present."""
    code_blocks = re.findall(r"```(?:python)?(.*?)```", raw_text, re.DOTALL)
    if code_blocks:
        return "\n".join(code_blocks).strip()
    return raw_text.strip()

def dq_generation_agent(state: AgentState) -> AgentState:
    messages = state.messages or []

    # Make sure messages are dicts (not LangChain message objects)
    messages = [
        {
            "role": getattr(m, "role", "assistant"),
            "content": getattr(m, "content", ""),
            "name": getattr(m, "name", None)
        } if not isinstance(m, dict) else m
        for m in messages
    ]

    if not state.dfs:
        return state.copy(update={
            "messages": messages + [{
                "role": "assistant",
                "content": "No DataFrames are available in memory.",
                "name": "DQ_Generator"
            }]
        })

    # Format metadata from DataFrames
    schema_metadata = ""
    for name, df in state.dfs.items():
        safe_name = sanitize_name(name)
        schema_metadata += f"Table: {safe_name}\nColumns: {', '.join(df.columns)}\n"

    # Get DQ code from LLM
    prompt = dq_pyspark_prompt.format(metadata=schema_metadata)
    raw_response = llm.invoke(prompt)
    
    # Ensure raw_response is string
    if hasattr(raw_response, "content"):

        raw_text = raw_response.content
    elif isinstance(raw_response, str):
        raw_text = raw_response
    else:
        raw_text = str(raw_response)

    dq_code = clean_llm_code_response(raw_text)

    return state.copy(update={
        "messages": messages + [{
            "role": "assistant",
            "content": dq_code,
            "name": "DQ_Generator"
        }]
    })

def get_dq_generation_agent():
    description = "This agent generates executable PySpark data quality functions for each DataFrame."
    return dq_generation_agent, description
