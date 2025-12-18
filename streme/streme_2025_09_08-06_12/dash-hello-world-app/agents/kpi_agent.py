from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from utils.helpers import strip_think_parser
from llm_provider import llm

# llm = ChatGroq(model="deepseek-r1-distill-llama-70b")

# Step 1: Domain inference prompt
domain_prompt = PromptTemplate.from_template("""
Given the following table schema or data description, infer the most likely business domain:

{schema}

Respond with a one-word domain like: finance, healthcare, logistics, marketing, HR, etc.
""")

# Step 2: Area suggestion prompt
area_prompt = PromptTemplate.from_template("""
You are a business analyst.

Suggest up to 5 relevant focus areas (business processes or KPIs) for the domain: {domain}.
Just return a comma-separated list. No explanation.
""")

# Step 3: KPI generation prompt
kpi_prompt = PromptTemplate.from_template("""
You are a Power BI expert analyst.

The following schema describes a set of tables and columns from a {domain} business database.
The business user is interested in tracking KPIs for the focus area: **{area}**

Schema:
{schema}

Your task:
- Infer relevant relationships across tables
- Generate only 10 high-impact KPIs for the selected area
- Output DAX-formatted measures like: `MeasureName = DAX_Formula`

Rules:
- No Excel functions
- No explanations, markdown, or comments
- Output: 10 DAX formulas, one per line
""")

def kpi_agent_node(state: dict) -> dict:
    schema = getattr(state, "schema", None) or state.messages[-1]["content"]
    domain = getattr(state, "domain", None)
    area = getattr(state, "area", None)

    # STEP 1: Infer domain
    if not domain:
        raw_domain = llm.invoke(domain_prompt.format(schema=schema))
        raw_domain_text = raw_domain.content if hasattr(raw_domain, "content") else str(raw_domain)
        domain = strip_think_parser(raw_domain_text).strip()
        # state["domain"] = domain

    # STEP 2: Suggest areas if area not provided
    if not area:
        raw_areas = llm.invoke(area_prompt.format(domain=domain))
        raw_areas_text = raw_areas.content if hasattr(raw_areas, "content") else str(raw_areas)
        areas_cleaned = strip_think_parser(raw_areas_text).strip()
        suggested_areas = [a.strip() for a in areas_cleaned.split(",") if a.strip()]
        area = suggested_areas[0] if suggested_areas else "general"
        # state["area"] = area
        # state["suggested_areas"] = suggested_areas  # optional for UI

    # STEP 3: Generate KPIs
    raw_response = llm.invoke(kpi_prompt.format(domain=domain, area=area, schema=schema))
    kpi_output = strip_think_parser(raw_response.content if hasattr(raw_response, "content") else str(raw_response)).strip()


    return {
        **state.dict(),
        "domain": domain,
        "area": area,
        "suggested_areas": suggested_areas,
        "kpis": kpi_output, #added Now  kpi_agent.py file (under return statement) 
        "messages": state.messages + [{
            "role": "assistant",
            "content": kpi_output,
            "name": "KPI"
        }]
    }

kpi_agent_description = "Infers domain and focus area from schema, then generates 10 KPIs in DAX format."

def get_kpi_agent():
    return kpi_agent_node, kpi_agent_description
