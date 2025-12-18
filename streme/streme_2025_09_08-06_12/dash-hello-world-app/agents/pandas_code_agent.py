from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from llm_provider import llm
from agents.agent_state import AgentState
from utils.pandas_exec_tool import pandas_exec, set_dfs_from_state

pandas_code_agent_description = (
    "Executes Pandas code on uploaded dataframes. "
    "Use `dfs['filename']` to access data. Assign final result to `result`."
)

def get_pandas_code_agent():
    tools = [pandas_exec]

    def pandas_code_agent_node(state: AgentState) -> AgentState:
        # Expose dfs to the execution tool
        set_dfs_from_state(state.dfs)

        # Dynamic system message based on what's loaded
        available_dfs = ", ".join(f"'{name}'" for name in state.dfs.keys())
        system_message = (
            f"You are a Pandas expert.\n\n"
            f"The user has uploaded the following dataframes: {available_dfs}.\n"
            "They are available in a dictionary named `dfs`, where each key is a table name and the value is a Pandas DataFrame.\n\n"
            "Use the tool `pandas_exec` to run any Python code.\n"
            "- Access data with `dfs['table']`\n"
            "- Assign your final output to `result`\n"
            "- Do not ask the user to upload files or provide code.\n"
            "- Just write and run the code using the tool."
        )

        agent = create_react_agent(llm, tools=tools, system_message=system_message)

        user_input = state.messages[-1]["content"]
        result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
        final_output = result["messages"][-1].content

        return state.copy(update={
            "messages": state.messages + [{
                "role": "assistant",
                "content": final_output,
                "name": "Pandas"
            }],
            "next_node": "supervisor"  # or "FINISH" if it’s terminal
        })

    return pandas_code_agent_node, pandas_code_agent_description
