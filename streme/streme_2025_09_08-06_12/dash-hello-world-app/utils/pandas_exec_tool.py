from langchain_core.tools import tool

# shared DFS injected from AgentState
dfs_from_state = {}

def set_dfs_from_state(dfs: dict):
    global dfs_from_state
    dfs_from_state = dfs

@tool
def pandas_exec(code: str) -> str:
    """Run Python Pandas code on uploaded files (using the `dfs` variable). Output must be assigned to `result`."""
    local_vars = {"dfs": dfs_from_state.copy()}
    try:
        exec(code, {}, local_vars)
        result = local_vars.get("result", "Code ran. Use `result = ...` to return output.")
        return str(result)
    except Exception as e:
        return f"Error: {e}"
