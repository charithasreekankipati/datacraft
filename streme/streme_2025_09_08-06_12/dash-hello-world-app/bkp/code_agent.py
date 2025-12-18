from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from utils.helpers import strip_think_parser
from llm_provider import llm
from langchain_core.prompts import ChatPromptTemplate #to be used for compatibility with ChatDatabricks

pyspark_prompt = ChatPromptTemplate.from_template("""
You are an expert PySpark developer.

You have access to the following Pandas DataFrames already loaded in memory: {available_dfs}

Each DataFrame has the following columns:
{schemas}

Task: Generate PySpark code to perform the following operation:
{instruction}

Guidelines:
- Use DataFrame API, not SQL
- Use Databricks syntax
- Only reference the provided DataFrames and columns
- Output ONLY the Python code without markdown or explanations
""")


# llm = ChatGroq(model="deepseek-r1-distill-llama-70b")

chain = pyspark_prompt | llm


def code_agent_node(state: dict) -> dict:
    user_message = state.messages[-1]["content"]
    
    # prompt_text = pyspark_prompt.format(instruction=user_message)
    response = chain.invoke({"instruction":user_message}) #["text"]
    response = strip_think_parser(response)

    return {
        **state.dict(),
        "messages": state.messages + [{
            "role": "assistant",
            "content": response,
            "name": "Coder",
        }]
    }

code_agent_description = "This agent generates PySpark code using DataFrame API from instructions."

def get_code_agent():
    return code_agent_node, code_agent_description
