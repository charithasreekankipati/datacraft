from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from utils.helpers import strip_think_parser
from llm_provider import llm

sql_prompt = PromptTemplate.from_template("""
You are a data warehouse expert working in Databricks.
Write only the SQL query (no explanation, markdown, or comments) for the following task:

{task}
""")

# llm = ChatGroq(model="deepseek-r1-distill-llama-70b")
chain = llm | sql_prompt

def sql_agent_node(state: dict) -> dict:
    user_message = state.messages[-1]["content"]
    response = chain.invoke({"task": user_message})["text"]
    response = strip_think_parser(response)

    return {
        **state.dict(),
        "messages": state.messages + [{
            "role": "assistant",
            "content": response,
            "name": "sql_coder",
        }]
    }

sql_agent_description = "This agent generates SQL queries for analytical tasks using Databricks conventions."

def get_sql_agent():
    return sql_agent_node, sql_agent_description
