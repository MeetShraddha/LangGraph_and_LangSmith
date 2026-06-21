"""
Multi-agent graph definition for LangGraph Studio.

This is the SAME graph from the notebook, moved into a plain .py module
so the `langgraph` CLI can load it. Studio needs a real module path
(e.g. "./graph.py:graph"), not a notebook -- this file is what
langgraph.json points to.

Run with:
    langgraph dev
from this directory (the one containing langgraph.json).
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
# from langgraph.checkpoint.memory import MemorySaver


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    next: str


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def search_web(query: str) -> str:
    """Search the web for up-to-date information on a topic."""
    # Replace with a real search tool (Tavily, Exa, SerpAPI, ...) for production use.
    return f"[stub search result] Top findings for '{query}': ..."


@tool
def run_python(code: str) -> str:
    """Execute a snippet of Python code and return any printed output or the
    value of a variable named `result`."""
    local_vars: dict = {}
    try:
        exec(code, {}, local_vars)
        return str(local_vars.get("result", local_vars))
    except Exception as exc:  # noqa: BLE001
        return f"Error while executing code: {exc}"


# ---------------------------------------------------------------------------
# LLM + worker agents
# ---------------------------------------------------------------------------
# ANTHROPIC_API_KEY is read from the environment (see .env.example).
llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

researcher_agent = create_react_agent(llm, tools=[search_web])
coder_agent = create_react_agent(llm, tools=[run_python])


# def researcher_node(state: AgentState) -> dict:
#     result = researcher_agent.invoke({"messages": state["messages"]})
#     last_message = result["messages"][-1]
#     # Forwarded as a HumanMessage so the conversation doesn't end on an
#     # assistant turn before it's handed back to the Supervisor.
#     return {"messages": [HumanMessage(content=last_message.content, name="Researcher")]}


# def coder_node(state: AgentState) -> dict:
#     result = coder_agent.invoke({"messages": state["messages"]})
#     last_message = result["messages"][-1]
#     return {"messages": [HumanMessage(content=last_message.content, name="Coder")]}

def researcher_node(state: AgentState) -> dict:
    result = researcher_agent.invoke({"messages": state["messages"]})
    last_message = result["messages"][-1]
    content = last_message.content or "No result returned."  # fallback
    return {"messages": [HumanMessage(content=content, name="Researcher")]}


def coder_node(state: AgentState) -> dict:
    result = coder_agent.invoke({"messages": state["messages"]})
    last_message = result["messages"][-1]
    content = last_message.content or "No result returned."  # fallback
    return {"messages": [HumanMessage(content=content, name="Coder")]}


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------
members = ["Researcher", "Coder"]


class RouteResponse(TypedDict):
    next: Literal["Researcher", "Coder", "FINISH"]


SUPERVISOR_PROMPT = (
    "You are a supervisor managing a conversation between these workers: "
    f"{members}. Given the conversation so far, decide which worker should "
    "act next to make progress on the user's request. If the request has "
    "been fully answered, respond with FINISH."
)

supervisor_llm = llm.with_structured_output(RouteResponse)


# def supervisor_node(state: AgentState) -> dict:
#     messages = [{"role": "system", "content": SUPERVISOR_PROMPT}] + state["messages"]
#     response = supervisor_llm.invoke(messages)
#     return {"next": response["next"]}

def supervisor_node(state: AgentState) -> dict:
    # Filter out messages with empty or whitespace-only content
    valid_messages = [
        m for m in state["messages"]
        if hasattr(m, "content") and m.content and str(m.content).strip()
    ]
    messages = [{"role": "system", "content": SUPERVISOR_PROMPT}] + valid_messages
    response = supervisor_llm.invoke(messages)
    return {"next": response["next"]}

# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
workflow = StateGraph(AgentState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Researcher", researcher_node)
workflow.add_node("Coder", coder_node)

workflow.add_edge(START, "Supervisor")
workflow.add_edge("Researcher", "Supervisor")
workflow.add_edge("Coder", "Supervisor")

workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state["next"],
    {"Researcher": "Researcher", "Coder": "Coder", "FINISH": END},
)

# Note: when running under `langgraph dev`, the platform provides its own
# persistence layer -- you generally don't need to pass a checkpointer here.
# It's included so the module also works if imported and run directly.
# memory = MemorySaver()
# graph = workflow.compile(checkpointer=memory)

graph = workflow.compile()
