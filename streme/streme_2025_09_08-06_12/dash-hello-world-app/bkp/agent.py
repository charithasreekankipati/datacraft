# agent.py
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel
from utils.helpers import strip_think_parser
from llm_provider import llm

# Import updated agents
from agents.code_agent import get_code_agent
from agents.sql_agent import get_sql_agent
from agents.kpi_agent import get_kpi_agent
from agents.genie_agent import get_genie_agent
from agents.supervisor_agent import get_supervisor_agent

# Initialize agent nodes + descriptions
code_agent_node, code_agent_description = get_code_agent()
sql_agent_node, sql_agent_description = get_sql_agent()
kpi_agent_node, kpi_agent_description = get_kpi_agent()
genie_agent_node, genie_agent_description = get_genie_agent()

# Worker list
worker_descriptions = {
    "Coder": code_agent_description,
    "sql_coder": sql_agent_description,
    "KPI": kpi_agent_description,
    "Genie": genie_agent_description
}

supervisor_agent_node, _ = get_supervisor_agent(worker_descriptions)

# LangGraph state model
class AgentState(BaseModel):
    messages: list
    next_node: str
    iteration_count: int

# Build LangGraph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("Coder", code_agent_node)
workflow.add_node("sql_coder", sql_agent_node)
workflow.add_node("KPI", kpi_agent_node)
workflow.add_node("Genie", genie_agent_node)
workflow.add_node("supervisor", supervisor_agent_node)

# Final answer summarizer node
def final_answer_node(state: dict) -> dict:
    from langchain_groq import ChatGroq
    # llm = ChatGroq(model="deepseek-r1-distill-llama-70b")
    prompt = "Summarize the assistant messages in response to the user's last question."
    messages = state.messages + [{"role": "user", "content": prompt}]
    answer = llm.invoke(messages)
    answer = strip_think_parser(answer.content)
    return {
        **state.dict(),
        "messages": state.messages + [answer]
    }

workflow.add_node("final_answer", final_answer_node)

# Set up graph flow
workflow.set_entry_point("supervisor")

for node in worker_descriptions:
    workflow.add_edge(node, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    lambda x: x.next_node,  
    {**{k: k for k in worker_descriptions.keys()}, "FINISH": "final_answer"},
)

workflow.add_edge("final_answer", END)

multi_agent = workflow.compile()

def get_multi_agent() -> CompiledStateGraph:
    return multi_agent
