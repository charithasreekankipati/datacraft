from langchain.prompts import PromptTemplate
from utils.helpers import strip_think_parser
from llm_provider import llm

# Step 1: Mermaid ER diagram generation prompt
er_prompt = PromptTemplate.from_template("""
You are an expert database modeler and Mermaid.js specialist.

The following schema describes a set of tables and columns:
{schema}

Your task:
- Generate a valid Mermaid ER diagram using `erDiagram` syntax.
- Mermaid must work with version 11.9.0 (no unsupported syntax).
- Do NOT wrap output in markdown fences like ```mermaid.
- Use clear table and column names.
- Show relationships between tables using:
    ||--o{{ for one-to-many
    ||--|| for one-to-one
    }}o--o{{ for many-to-many
- Put each table definition on its own line.
- No extra text or explanation — output Mermaid code only.

Example:
erDiagram
    CUSTOMER ||--o{{ ORDER : places
    ORDER ||--|{{ LINE_ITEM : contains
""")

def get_er_diagram_agent(schema) -> str:
    """Takes schema (string or dataframe info) and returns Mermaid ER diagram code."""
    # If schema is a DataFrame dict from st.session_state["dfs"], convert to string
    if isinstance(schema, dict):
        schema_str = "\n".join([f"Table: {name}, Columns: {', '.join(df.columns)}" 
                                for name, df in schema.items()])
    else:
        schema_str = str(schema)

    # Generate Mermaid code
    raw_response = llm.invoke(er_prompt.format(schema=schema_str))
    er_code = strip_think_parser(
        raw_response.content if hasattr(raw_response, "content") else str(raw_response)
    ).strip()

    # Remove accidental code fences
    er_code = er_code.replace("```mermaid", "").replace("```", "").strip()

    return er_code
