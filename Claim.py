"""
claim_state.py
================
WHY THIS FILE EXISTS:
Every LangGraph node receives the *entire state* as input and returns a dict
of the keys it wants to update. LangGraph merges that dict back into the
state automatically. So the state schema is effectively the "API contract"
between all our agents.

We split the schema into two conceptual halves:
  1. INPUT fields  -> filled in once, when the claim is first submitted.
  2. OUTPUT fields -> filled in progressively, one per agent, as the claim
                      flows through the graph.

Using TypedDict (not a plain dict) gives us autocomplete + type-checking
in our IDE and makes the contract explicit and self-documenting.
"""

from typing import TypedDict, List, Optional, Dict, Any


class ClaimState(TypedDict, total=False):
    # ---------- INPUT: submitted by the claimant / Streamlit form ----------
    claim_id: str
    claimant_name: str
    policy_number: str
    policy_type: str          # "health" | "auto" | "life"
    policy_status: str        # "active" | "expired" | "lapsed"
    policy_start_date: str    # ISO format "YYYY-MM-DD"
    policy_end_date: str      # ISO format "YYYY-MM-DD"
    coverage_limit: float     # max amount the policy will pay out
    incident_date: str        # ISO format "YYYY-MM-DD"
    claim_amount: float
    claim_description: str
    documents_submitted: List[str]
    prior_claims_count: int   # how many claims this policyholder filed before

    # ---------- OUTPUT: written by our agents as the claim is processed -----
    doc_verification: Dict[str, Any]   # {"status": "complete"/"incomplete", "missing": [...], "note": "..."}
    eligibility_check: Dict[str, Any]  # {"eligible": bool, "reasons": [...], "note": "..."}
    fraud_check: Dict[str, Any]        # {"fraud_score": int, "flags": [...], "note": "..."}
    claim_summary: str                 # human-readable synthesis of all of the above

    route_decision: str                # "auto_approve" | "auto_reject" | "human_review"
    final_status: str                  # "Approved" | "Rejected" | "Pending Human Review"
    final_reason: str
    human_feedback: Optional[str]      # notes left by the human reviewer, if any