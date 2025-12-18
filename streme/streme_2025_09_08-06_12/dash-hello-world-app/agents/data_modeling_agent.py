from agents.agent_state import AgentState
from langchain_core.prompts import PromptTemplate
from llm_provider import llm
import re

data_modeling_prompt = PromptTemplate.from_template("""
You are an expert data modeler specializing in Kimball's dimensional modeling techniques.

Your task is to:
1. Design and generate the DDL for an optimal dimensional model (star or snowflake schema) based on the provided **entire consolidated source schema**.
2. Then generate a Mermaid ER diagram using the generated tables and relationships.

---

PART 1: SQL DDL GENERATION

Output only raw SQL DDL code (no markdown, no explanations, no comments) for the dimensional model.

Source schema definitions (treat this as a single, comprehensive view of all available source data):
---
{schema}
---

Follow these guidelines for the **single, unified SQL output**:

1.  **Model Design**: Analyze the provided schema to infer the most appropriate dimension tables and fact tables.
    * **Dimensions**: Should represent descriptive entities.
    * **Facts**: Should capture business processes or events.
    * Aim for a logical and efficient star or snowflake schema design.

2.  **Column Inclusion**:
    * **include all columns from source schema, do not skip any columns**
    * Re-arrange existing columns into appropriate dimension and fact tables as per dimensional modeling best practices.

3.  **Naming Conventions**:
    * Table names must be prefixed with `dim_` for dimensions or `fact_` for facts.
    * All table and column names must be lowercase snake_case.

4.  **Key Generation**:
    * Generate a `BIGINT PRIMARY KEY` surrogate key for every dimension and fact table. Use the pattern `[table_name]_sk`.
    * Include relevant natural keys from the source schema in dimension tables. Make them `NOT NULL UNIQUE` if they reliably identify a unique entity in the source.

5.  **Relationships**:
    * Define foreign key relationships using the generated surrogate keys.
    * Use `FOREIGN KEY .. REFERENCES` construct to declare foreign keys in the DDL statements.

6.  **Data Types**:
    * Suggest optimal and consistent data types for each column (e.g., `BIGINT` for IDs, `TEXT` or `VARCHAR(255)` for strings, `TIMESTAMP WITH TIME ZONE` for timestamps, `DATE` for dates).

7.  **Consolidation and Uniqueness**:
    * The final output must be a single, cohesive set of DDL statements.
    * **Each dimension table and each fact table must be defined ONLY ONCE in the entire SQL output.** Consolidate all relevant attributes from across the input schema into their respective single table definitions. Avoid any redundant table definitions.

8.  **Temporal Dimensions**:
    * If the source schema contains date or timestamp attributes that could benefit from a dedicated time dimension, include a `dim_date` table with standard date attributes.

9.  **Data Sources**:
    * If we have the same dataset from different sources then add `data_source`, `granularity` column in the final table to distinguish both the sources.

---

PART 2: MERMAID ER DIAGRAM

After the SQL DDL output, generate a valid Mermaid ER diagram using this format:

- Start with: `erDiagram`
- For each table:
    - List all columns and mark surrogate keys with `PK`, foreign keys with `FK`, others as plain.
- Use this syntax for relationships:
    TableA ||--o{{ TableB : "relationship_name"

**Output only raw Mermaid syntax. Do not include markdown or triple backticks. 
Do not include any explanations or comments.**
Make sure the Mermaid section reflects all fact/dimension tables and their foreign key relationships as defined in the SQL DDL.
""")


def sanitize_name(name: str) -> str:
    return re.sub(r'\W|^(?=\d)', '_', name)

def clean_llm_code_response(raw_text: str) -> str:
    """Remove markdown fences like ```sql ... ``` if present."""
    code_blocks = re.findall(r"```(?:sql)?(.*?)```", raw_text, re.DOTALL)
    if code_blocks:
        return "\n".join(code_blocks).strip()
    return raw_text.strip()

# ------------------- ER DIAGRAM HELPERS -------------------

def parse_ddl_to_er(ddl: str):
    tables = {}
    relationships = []

    current_table = None
    for line in ddl.splitlines():
        line = line.strip()

        # Start of CREATE TABLE
        create_match = re.match(r"CREATE TABLE (\w+)", line, re.IGNORECASE)
        if create_match:
            current_table = create_match.group(1)
            tables[current_table] = {"columns": [], "pk": []}
            continue

        # End of CREATE TABLE
        if current_table and line.startswith(");"):
            current_table = None
            continue

        # Column definition
        if current_table and line and not line.upper().startswith("FOREIGN KEY") and not line.upper().startswith("PRIMARY KEY"):
            column_name = line.split()[0].rstrip(',')
            tables[current_table]["columns"].append(column_name)

        # Primary Key
        if "PRIMARY KEY" in line:
            pk_match = re.findall(r"\(([^)]+)\)", line)
            if pk_match:
                pk_cols = [col.strip() for col in pk_match[0].split(',')]
                tables[current_table]["pk"].extend(pk_cols)

        # Foreign Key
        fk_match = re.match(r"FOREIGN KEY \((\w+)\) REFERENCES (\w+)\((\w+)\)", line, re.IGNORECASE)
        if fk_match:
            from_col, to_table, to_col = fk_match.groups()
            relationships.append((current_table, from_col, to_table, to_col))

    return tables, relationships

def render_mermaid_er(tables, relationships):
    lines = ["```mermaid", "erDiagram"]

    for table, meta in tables.items():
        lines.append(f"    {table} {{")
        for col in meta["columns"]:
            if col in meta["pk"]:
                lines.append(f"        BIGINT {col} PK")
            else:
                lines.append(f"        string {col}")
        lines.append("    }")

    for src_table, src_col, tgt_table, tgt_col in relationships:
        lines.append(f"    {src_table} |--|| {tgt_table} : {src_col}")

    lines.append("```")
    return "\n".join(lines)

# ------------------- MAIN AGENT FUNCTION -------------------

def data_modeling_agent(state: AgentState) -> AgentState:
    messages = state.messages or []

    # Ensure messages are plain dicts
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
                "name": "Modeling_Generator"
            }]
        })

    # Build schema string from DataFrames
    schema_metadata = ""
    for name, df in state.dfs.items():
        safe_name = sanitize_name(name)
        schema_metadata += f"Table: {safe_name}\nColumns: {', '.join(df.columns)}\n"

    # Generate DDL from LLM
    prompt = data_modeling_prompt.format(schema=schema_metadata)
    raw_response = llm.invoke(prompt).content
    ddl_code = clean_llm_code_response(raw_response)

    # Generate ER diagram from DDL
    tables, relationships = parse_ddl_to_er(ddl_code)
    mermaid_diagram = render_mermaid_er(tables, relationships)

    # Return both DDL and ER diagram
    return state.copy(update={
        "messages": messages + [
            {
                "role": "assistant",
                "content": ddl_code,
                "name": "Modeling_Generator"
            },
            {
                "role": "assistant",
                "content": "Here is the ER diagram based on the generated DDL:\n\n" + mermaid_diagram,
                "name": "ER_Diagram_Generator"
            }
        ]
    })

def get_data_modeling_agent():
    description = "This agent generates dimensional model DDL (Kimball-style) from source schema."
    return data_modeling_agent, description
