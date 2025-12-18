from agents.agent_state import AgentState
from llm_provider import llm

from agents.agent_state import AgentState
from llm_provider import llm
from agents.examples_snippets import DG_EXAMPLES  # <-- import your few-shots

#utility to show code history with diff
import difflib

def compute_diff(before: str, after: str) -> str:
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    diff = difflib.unified_diff(before_lines, after_lines, lineterm="")
    return "\n".join(diff)


def code_improver_agent_node(state: AgentState, improvement_task: str) -> AgentState:
    """
    Improves/extends existing PySpark DLT code based on the given task.
    """

    messages = state.messages or []
    base_code = getattr(state, "pyspark_code", "")
    sensitive_metadata = getattr(state, "sensitive_metadata", None)

    if not base_code.strip():
        return state.copy(update={
            "messages": messages + [{
                "role": "assistant",
                "name": "code_improver",
                "content": "No base PySpark code available. Generate it first."
            }]
        })

    # Auto-inject DG few-shots if task mentions governance
    if "governance" in improvement_task.lower() or "dg" in improvement_task.lower():
        improvement_task = f"""{improvement_task}

Use ONLY the following Unity Catalog governance syntax examples:
{DG_EXAMPLES}
"""

    prompt = f"""
    You are a Databricks coding assistant. Improve the given PySpark DLT code according to the task.

    Task: {improvement_task}

    Current Code:
    {base_code}

    Sensitive Metadata (for DG rules):
    {sensitive_metadata or "None provided"}

    Requirements:
    - Append or modify only where needed
    - Output ONLY valid PySpark code and SQL with @dlt syntax
    - No explanations, no markdown
    """

    answer = llm.invoke(prompt)
    answer_text = getattr(answer, "content", None) or str(answer)

    # updated_code = f"{base_code}\n\n{answer_text}".strip()
    updated_code = answer_text.strip()

    # calculating diff for history
    before = base_code
    after = updated_code
    diff = compute_diff(before, after)

    history_entry = {
        "task": improvement_task,
        "before": before,
        "after": after,
        "diff": diff
    }

    return state.copy(update={
        "messages": messages + [{
            "role": "assistant",
            "content": "updated pyspark code applied",
            "name": "code_improver"
        }],
        "pyspark_code": after,
        "canvas_code": (state.canvas_code or "") + "\n\n" + answer_text,
        "code_history": (getattr(state, "code_history", []) or []) + [history_entry]
    })



def get_code_improver_agent():
    return code_improver_agent_node, "Improves PySpark DLT code with DG, DQ, or mapping updates"
