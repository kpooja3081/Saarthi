from langgraph.graph import StateGraph, START, END
from llm_gateway import call_llm
from typing import TypedDict

class AgentState(TypedDict):
    objective: str
    response: str
def reasoning_node(state: AgentState):
    response = call_llm(state["objective"])
    return {"response": response}
builder = StateGraph(AgentState)

builder.add_node("reasoning", reasoning_node)

builder.add_edge(START, "reasoning")
builder.add_edge("reasoning", END)

agent = builder.compile()

if __name__ == "__main__":

    initial_state = {
        "objective": "Introduce yourself as Saarthi.",
        "response": ""
    }

    result = agent.invoke(initial_state)

    print(result)