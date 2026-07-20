from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from schemas import ClaimState
from agents import (
    document_verification_agent,
    eligibility_check_agent,
    fraud_detection_agent,
    claim_summary_agent,
    human_approval_agent,
    auto_approve_node,
    auto_reject_node,
)


def decide_route(state: ClaimState) -> str:
    decision = state.get("recommended_decision", "human_review")
    if decision == "approve":
        return "auto_approve"
    elif decision == "reject":
        return "auto_reject"
    else:
        return "human_approval"


def build_graph():
    graph = StateGraph(ClaimState)

    graph.add_node("document_verification", document_verification_agent)
    graph.add_node("eligibility_check", eligibility_check_agent)
    graph.add_node("fraud_detection", fraud_detection_agent)
    graph.add_node("claim_summary", claim_summary_agent)
    graph.add_node("human_approval", human_approval_agent)
    graph.add_node("auto_approve", auto_approve_node)
    graph.add_node("auto_reject", auto_reject_node)

    graph.add_edge(START, "document_verification")
    graph.add_edge(START, "eligibility_check")
    graph.add_edge(START, "fraud_detection")

    graph.add_edge("document_verification", "claim_summary")
    graph.add_edge("eligibility_check", "claim_summary")
    graph.add_edge("fraud_detection", "claim_summary")

    graph.add_conditional_edges(
        "claim_summary",
        decide_route,
        {
            "auto_approve": "auto_approve",
            "auto_reject": "auto_reject",
            "human_approval": "human_approval",
        },
    )

    graph.add_edge("auto_approve", END)
    graph.add_edge("auto_reject", END)
    graph.add_edge("human_approval", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


claim_graph = build_graph()


if __name__ == "__main__":
    print("Graph compiled successfully")
    print("Nodes:", list(claim_graph.get_graph().nodes.keys()))