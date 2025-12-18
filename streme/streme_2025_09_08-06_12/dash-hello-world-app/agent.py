# agent.py
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel
from utils.helpers import strip_think_parser
from llm_provider import llm
 
# Import updated agents
# from agents.code_agent import get_code_agent
# from agents.sql_agent import get_sql_agent
from agents.kpi_agent import get_kpi_agent
from agents.genie_agent import get_genie_agent
from agents.qna_agent import get_qna_agent
from agents.pandas_code_agent import get_pandas_code_agent
from agents.supervisor_agent import get_supervisor_agent
from agents.dq_agent import get_dq_generation_agent
from agents.data_modeling_agent import get_data_modeling_agent
# from agents.fhir_mapper_agent import get_fhir_mapper_agent
from agents.rag_mapper_agent import get_rag_mapper_agent
from agents.data_governance_agent import get_dg_detection_agent
from agents.bricks_code_agent import get_bricks_coder_agent
from agents.system_assessment_agent import get_system_assessment_agent


# from agents.resource_mapper_agent import get_resource_mapper_agent
 
from agents.agent_state import AgentState
 
# Initialize agent nodes + descriptions
# code_agent_node, code_agent_description = get_code_agent()
pandas_code_agent_node, pandas_code_agent_description = get_pandas_code_agent()
# sql_agent_node, sql_agent_description = get_sql_agent()
kpi_agent_node, kpi_agent_description = get_kpi_agent()
genie_agent_node, genie_agent_description = get_genie_agent()
qna_agent_node, qna_agent_description = get_qna_agent()
dq_agent_node, dq_agent_description = get_dq_generation_agent()
data_modeling_agent_node, data_modeling_agent_description = get_data_modeling_agent()
# fhir_mapper_node, fhir_mapper_description = get_fhir_mapper_agent()
rag_node, rag_desc = get_rag_mapper_agent("fhir")
data_governance_agent_node, data_governance_agent_description = get_dg_detection_agent()
bricks_coder_agent_node, bricks_coder_agent_description = get_bricks_coder_agent()
system_assessment_node, system_assessment_description = get_system_assessment_agent()


# TODO : Pran
# rag_node, rag_desc = get_rag_mapper_agent(
#     standard="acord",
#     resource_index="datacraft.default.cdm_acord_resource",
#     column_index="datacraft.default.cdm_acord_column"
# )

# resource_mapper_agent_node, resource_mapper_agent_description = get_resource_mapper_agent()
 
# Worker list
worker_descriptions = {
    #"Coder": pandas_code_agent_description,
    "Coder" : bricks_coder_agent_description,
    # "sql_coder": sql_agent_description,
    "KPI": kpi_agent_description,
    # "Genie": genie_agent_description
    "QNA": qna_agent_description,
    "DQ": dq_agent_description,
    "DG": data_governance_agent_description,
    "DataModeling": data_modeling_agent_description,
    # "FHIRMapper": fhir_mapper_description,
    "RagMapper": rag_desc,
    # "ResourceMapper" : resource_mapper_agent_description
    "SystemAssessment": system_assessment_description,
}
 
supervisor_agent_node, _ = get_supervisor_agent(worker_descriptions)
 
 
# Build LangGraph
workflow = StateGraph(AgentState)
 
# Add nodes
#workflow.add_node("Coder", pandas_code_agent_node)
workflow.add_node("Coder", bricks_coder_agent_node)
workflow.add_node("QNA", qna_agent_node)
workflow.add_node("DQ", dq_agent_node)
workflow.add_node("DG", data_governance_agent_node)
workflow.add_node("DataModeling", data_modeling_agent_node)
# workflow.add_node("FHIRMapper", fhir_mapper_node)
workflow.add_node("RagMapper", rag_node)
# workflow.add_node("ResourceMapper", resource_mapper_agent_node)
# workflow.add_node("sql_coder", sql_agent_node)
workflow.add_node("KPI", kpi_agent_node)
# workflow.add_node("Genie", genie_agent_node)
workflow.add_node("SystemAssessment", system_assessment_node)
workflow.add_node("supervisor", supervisor_agent_node)
 
# Final answer summarizer node
# def final_answer_node(state: dict) -> dict:
#     # from langchain_groq import ChatGroq
#     # llm = ChatGroq(model="deepseek-r1-distill-llama-70b")
#     prompt = "Summarize the assistant messages in response to the user's last question."
#     messages = state.messages + [{"role": "user", "content": prompt}]
#     answer = llm.invoke(messages)
#     answer = strip_think_parser(answer.content)
#     return {
#     **state.dict(),
#     "messages": state.messages + [{
#         "role": "assistant",
#         "content": answer,
#         "name": "final_answer"
#     }]
# }
 
def final_answer_node(state: AgentState) -> AgentState:
    from utils.helpers import strip_think_parser  # optional if you're using think tags
    from llm_provider import llm
 
    # Try to extract the last actual assistant/tool reply
    last_tool_msg = next(
        (m for m in reversed(state.messages) if m["role"] == "assistant" and m.get("name") not in ["supervisor", "final_answer"]),
        None
    )
 
    if last_tool_msg:
        summary = last_tool_msg["content"]
    else:
        summary = "I couldn't find a valid result from the tool to summarize."
 
    # Optionally summarize using LLM if you want a cleaner final statement
    summarization_prompt = [
        {"role": "system", "content": "Summarize the assistant's final answer in a concise and helpful way."},
        {"role": "user", "content": summary}
    ]
    final_response = llm.invoke(summarization_prompt).content
    final_response = strip_think_parser(final_response)
 
    return state.copy(update={
        "messages": state.messages + [{
            "role": "assistant",
            "content": final_response,
            "name": "final_answer"
        }]
    })
 
 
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
