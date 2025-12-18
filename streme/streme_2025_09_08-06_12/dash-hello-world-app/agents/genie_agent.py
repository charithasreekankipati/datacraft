from databricks.sdk import WorkspaceClient
from databricks_langchain.genie import GenieAgent
import os
from utils.helpers import strip_think_parser
# from llm_provider import llm

def genie_agent_node(state: dict) -> dict:
    user_message = state.messages[-1]["content"]

    genie_agent = GenieAgent(
        genie_space_id="01f06315cf9a1ba389ea596cc3f19992",
        genie_agent_name="Genie",
        description="Databricks Genie agent for business data Q&A.",
        client=WorkspaceClient(
            host=os.getenv("DB_MODEL_SERVING_HOST_URL"),
            token=os.getenv("DATABRICKS_GENIE_PAT"),
        ),
    )

    # response = genie_agent.invoke(user_message)["text"]
    response = genie_agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    response_text = response.strip() if isinstance(response, str) else str(response)
    response = strip_think_parser(response_text)

    return {
        **state.dict(),
        "messages": state.messages + [{
            "role": "assistant",
            "content": response,
            "name": "Genie",
        }]
    }

genie_agent_description = "This Genie agent can answer questions based on a business database with enterprise data."

def get_genie_agent():
    return genie_agent_node, genie_agent_description
