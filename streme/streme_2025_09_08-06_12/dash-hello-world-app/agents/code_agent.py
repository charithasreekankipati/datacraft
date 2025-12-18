from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from utils.helpers import strip_think_parser
from llm_provider import llm
from langchain_core.prompts import ChatPromptTemplate #to be used for compatibility with ChatDatabricks
from databricks_langchain import UCFunctionToolkit
from langgraph.prebuilt import create_react_agent
from agents.agent_state import AgentState

from utils.uc_sql_tool import get_connection

conn = get_connection("http_dummy") #actual http is currently hardcoded inside func
with conn.cursor() as cursor:
            cursor.execute(f"USE CATALOG datacraft")
            cursor.execute(f"USE SCHEMA default")

tools = []
# system.ai.python_exec , sql_exec
# TODO if desired, add additional tools and update the description of this agent
uc_tool_names = ["system.ai.*"]
uc_toolkit = UCFunctionToolkit(function_names=uc_tool_names)
tools.extend(uc_toolkit.tools)
code_agent_description = (
    "The Coder agent specializes in solving programming challenges, generating code snippets, debugging issues, and explaining complex coding concepts.",
)
code_agent = create_react_agent(llm, tools=tools)


# pyspark_prompt = ChatPromptTemplate.from_template("""
# You are an expert PySpark developer.

# You have access to the following Pandas DataFrames already loaded in memory: {available_dfs}

# Each DataFrame has the following columns:
# {schemas}

# Task: Generate PySpark code to perform the following operation:
# {instruction}

# Guidelines:
# - Use DataFrame API, not SQL
# - Use Databricks syntax
# - Only reference the provided DataFrames and columns
# - Output ONLY the Python code without markdown or explanations
# """)


# # llm = ChatGroq(model="deepseek-r1-distill-llama-70b")

# chain = pyspark_prompt | llm


def code_agent_node(state: AgentState) -> AgentState:
    messages = state.messages
    if not messages or not messages[-1].get("content", "").strip():
        new_messages = messages + [{
            "role": "assistant",
            "content": "No valid instruction found for Coder.",
            "name": "Coder"
        }]
        return state.copy(update={"messages": new_messages})

    user_message = messages[-1]["content"]

    # ReAct agent expects full chat history dict
    input_dict = {"messages": messages}

    # Returns a dict with messages, not a string!
    result = code_agent.invoke(input_dict)

    # Get the latest assistant message
    final_response = result["messages"][-1].content
    final_response = strip_think_parser(final_response)

    new_messages = messages + [{
        "role": "assistant",
        "content": final_response,
        "name": "Coder"
    }]

    return state.copy(update={"messages": new_messages})


# code_agent_description = "This agent generates PySpark code using DataFrame API from instructions."
code_agent_description = "The Coder agent specializes in solving programming challenges, generating code snippets, debugging issues, and explaining complex coding concepts."

def get_code_agent():
    return code_agent_node, code_agent_description
