from agents.agent_state import AgentState
from llm_provider import llm

def nl_to_dq_rules(state: AgentState, nl_rules: list[str]) -> AgentState:
    """
    Convert natural language DQ rules into SQL/DLT EXPECT constraints.
    """

    prompt = f"""
    You are a Databricks assistant. Convert the following natural language data quality rules
    into valid Delta Live Tables EXPECT constraints (PySpark/SQL).

    Examples:
    - "customer_id must not be null" ->
      CONSTRAINT valid_customer_id EXPECT (customer_id IS NOT NULL)

    - "age must be greater than 18" ->
      CONSTRAINT valid_age EXPECT (age > 18)

    - "email should be a valid email format" ->
      CONSTRAINT valid_email EXPECT (email RLIKE '^[A-Za-z0-9+_.-]+@[A-Za-z0-9.-]+$')

    Rules to convert:
    {nl_rules}

    Requirements:
    - Only output valid EXPECT constraints (one per line).
    - No explanations, no markdown, no extra text.
    """

    answer = llm.invoke(prompt)
    answer_text = getattr(answer, "content", None) or str(answer)

    # Split into lines and strip
    dq_constraints = [line.strip() for line in answer_text.splitlines() if line.strip()]

    return state.copy(update={
        "dq_rules": dq_constraints,
        "messages": (state.messages or []) + [{
            "role": "assistant",
            "name": "dq_rule_agent",
            "content": "\n".join(dq_constraints)
        }]
    })
