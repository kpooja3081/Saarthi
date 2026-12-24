from typing import TypedDict
from click import prompt
from contracts import EvaluationResult
from langgraph.graph import StateGraph, START, END
from llm_gateway import call_llm_result

# 1. Define shared State
class AgentState(TypedDict):
    objective: str
    plan: str

    response: str
    evaluation: str
    planning_complete: bool
    reasoning_complete: bool
    evaluation_complete: bool
    reasoning_attempts: int
    max_reasoning_attempts: int
    quality_score: float
    quality_threshold: float
    quality_accepted: bool

    improvement_attempts: int
    max_improvement_attempts: int


# 2. Planning nodeok
def planning_node(state: AgentState):
    print("Executing planning node...")

    prompt = f"""
    Objective: {state['objective']}

    You are a planning agent, not an execution agent.

    Create a concise execution strategy.

    Rules:
    - Maximum 5 steps.
    - Maximum 100 words.
    - Do not execute the objective.
    - Do not generate the final deliverable.
    - Return only the execution plan.
    """

    result = call_llm_result(prompt, max_tokens=500)

    return {
        "plan": result.content,
        "planning_complete": result.is_complete
    }
# 3. Reasoning node
def reasoning_node(state: AgentState):
    print("Executing reasoning node...")

    prompt = f"""
    Objective: {state['objective']}
    Plan: {state['plan']}

    Execute the plan and produce the requested deliverable.
    """

    attempt = state["reasoning_attempts"]

    token_budget = 2000 + (attempt * 1000)

    print(f"Attempt: {attempt + 1}")
    print(f"Token budget: {token_budget}")

    result = call_llm_result(
        prompt,
        max_tokens=token_budget
    )

    return {
        "response": result.content,
        "reasoning_complete": result.is_complete,
        "reasoning_attempts": attempt + 1
    }
# 4. Evaluation node
def evaluation_node(state: AgentState):
    print("Executing evaluation node...")

    schema = EvaluationResult.model_json_schema()

    prompt = f"""
    Objective: {state['objective']}
    Plan: {state['plan']}
    Response: {state['response']}

    Evaluate the response against the objective.

    Return only valid JSON matching this schema:

    {schema}

    Rules:
    - Score each dimension from 0 to 100.
    - Be critical and evidence-based.
    - Maximum 3 gaps.
    - Maximum 3 recommendations.
    - Keep each recommendation concise.
    - Do not include markdown or additional commentary.
    """

    result = call_llm_result(prompt, max_tokens=1500)

    if not result.is_complete:
        return {
            "evaluation": result.content,
            "evaluation_complete": False
        }

    try:
        evaluation = EvaluationResult.model_validate_json(
            result.content
        )

        print(f"Overall score: {evaluation.overall_score}")

        return {
            "evaluation": evaluation.model_dump_json(indent=4),
            "evaluation_complete": True
        }

    except ValueError as error:
        print(f"Evaluation validation failed: {error}")

        return {
            "evaluation": result.content,
            "evaluation_complete": False
        }
# Routing function
# Routing functions

def route_after_planning(state: AgentState) -> str:
    if state["planning_complete"]:
        return "reasoning"

    return "end"


def route_after_reasoning(state: AgentState) -> str:
    if state["reasoning_complete"]:
        return "evaluation"

    if state["reasoning_attempts"] < state["max_reasoning_attempts"]:
        return "retry"

    return "end"
# 5. Build graph
builder = StateGraph(AgentState)

builder.add_node("planning", planning_node)
builder.add_node("reasoning", reasoning_node)
builder.add_node("evaluation", evaluation_node)


# 6. Connect edges
# 6. Connect edges
builder.add_edge(START, "planning")

builder.add_conditional_edges(
    "planning",
    route_after_planning,
    {
        "reasoning": "reasoning",
        "end": END
    }
)

builder.add_conditional_edges(
    "reasoning",
    route_after_reasoning,
    {
        "evaluation": "evaluation",
        "retry": "reasoning",
        "end": END
    }
)

builder.add_edge("evaluation", END)
# 7. Compile graph
agent = builder.compile()


# 8. Execute graph
if __name__ == "__main__":
    initial_state = {
        "objective": "Explain RAG in five bullet points, using a maximum of 100 words.",
        "plan": "",
        "response": "",
        "evaluation": "",

        "planning_complete": False,
        "reasoning_complete": False,
        "evaluation_complete": False,

        "reasoning_attempts": 0,
        "max_reasoning_attempts": 3,

        "quality_score": 0.0,
        "quality_threshold": 85.0,
        "quality_accepted": False,

        "improvement_attempts": 0,
        "max_improvement_attempts": 2
    }

    result = agent.invoke(initial_state)

    for key, value in result.items():
        print(f"\n--- {key.upper()} ---")
        print(value)