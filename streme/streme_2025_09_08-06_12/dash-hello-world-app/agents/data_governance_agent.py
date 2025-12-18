# agents/data_governance_agent.py
import re
import json
import ast
from agents.agent_state import AgentState
from langchain_core.prompts import PromptTemplate
from llm_provider import llm

# ---------------------- Prompt ----------------------
dg_prompt = PromptTemplate(
    input_variables=["metadata"],
    template="""
You are a Data Governance and Compliance specialist.

Your task is to detect and classify sensitive data (PII/PHI) from given table schemas.

Metadata:
{metadata}

Instructions:
- Respond ONLY with a valid JSON object, nothing else.
- Use this exact format:

{{
  "table_name": {{
    "column_name": {{"type": "PII" or "PHI", "category": "<category>"}}
  }}
}}

Rules:
- ONLY include columns that are actually sensitive (PII/PHI).
- Ignore generic, technical, or non-sensitive columns (e.g., counts, flags, IDs without personal meaning).
- Consider domains such as Healthcare, Finance, and Insurance:
  - Examples of sensitive PII: name, email, phone, address, SSN, passport, account_number.
  - Examples of sensitive PHI: medical_record_number, diagnosis, treatment_date, prescription, insurance_id.
  - Financial-sensitive: credit_card, bank_account, CVV, tax_id.
- If no sensitive columns are found in a table, return an empty object for that table.

Output must be strictly valid JSON, no explanations or markdown.
"""
)

# ---------------------- Helpers ----------------------
def sanitize_name(name: str) -> str:
    """Make table names safe for JSON keys."""
    return re.sub(r'\W|^(?=\d)', '_', name)

def clean_llm_dict_response(raw_text: str):
    """Safely parse LLM response into Python dict."""
    raw = raw_text.strip()

    # Remove code fences if model adds them
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*", "", raw)
        raw = raw.rstrip("```").strip()

    try:
        return json.loads(raw)
    except Exception:
        try:
            return ast.literal_eval(raw)
        except Exception:
            return {"error": "Failed to parse LLM response", "raw_output": raw_text}

# ---------------------- Main Agent ----------------------
def dg_detection_agent(state: AgentState) -> AgentState:
    """Run Data Governance detection on DataFrames in AgentState."""
    messages = state.messages or []

    # Ensure messages are dicts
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
                "name": "DG_Detector"
            }]
        })

    # Collect schema metadata
    schema_metadata = ""
    for name, df in state.dfs.items():
        safe_name = sanitize_name(name)
        schema_metadata += f"Table: {safe_name}\nColumns: {', '.join(df.columns)}\n"

    # Call LLM
    formatted_prompt = dg_prompt.format(metadata=schema_metadata)
    raw_response = llm.invoke([
        {"role": "system", "content": "You are a Data Governance and Compliance specialist."},
        {"role": "user", "content": formatted_prompt}
    ])
    
    raw_text = getattr(raw_response, "content", str(raw_response))
    dg_metadata = clean_llm_dict_response(raw_text)

    # --- Parse results ---
    pii_cols, phi_cols = [], []
    if isinstance(dg_metadata, dict):
        for table, cols in dg_metadata.items():
            if not isinstance(cols, dict):
                continue
            for col, details in cols.items():
                if not isinstance(details, dict):
                    continue
                if details.get("type") == "PII":
                    pii_cols.append(col)
                elif details.get("type") == "PHI":
                    phi_cols.append(col)

    return state.copy(update={
        "messages": messages + [{
            "role": "assistant",
            "content": json.dumps(dg_metadata, indent=2),
            "name": "DG_Detector"
        }],
        "sensitive_metadata": dg_metadata,
        "pii_columns": pii_cols,
        "phi_columns": phi_cols,
    })

# ---------------------- Exporter ----------------------
def get_dg_detection_agent():
    description = (
        "The Data Governance Agent analyzes DataFrame schemas to detect sensitive "
        "data elements (PII/PHI). It uses LLM classification to identify columns "
        "such as names, emails, SSNs, dates of birth, or medical IDs, and assigns "
        "each to a sensitivity type ('PII' or 'PHI') with a category "
        "(e.g., 'Identifier', 'Contact Information', 'Health Record', 'Financial'). "
        "The agent returns a structured JSON metadata object stored in AgentState "
        "so other agents or compliance workflows can consume it."
    )
    return dg_detection_agent, description
