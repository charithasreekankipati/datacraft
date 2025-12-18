# # # llm_provider.py
# from databricks_langchain import ChatDatabricks

# LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"
# llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)

# using groq to reduce cost
from langchain_groq import ChatGroq
import os 
from databricks.sdk.runtime import dbutils


os.environ["GROQ_API_KEY"] = dbutils.secrets.get(
    scope="my-app-secrets",
    key="groq_api_key"
)

llm = ChatGroq(
    # model_name="deepseek-r1-distill-llama-70b"
    model_name = "llama-3.3-70b-versatile"
)

