import json

from langgraph.types import interrupt

from schemas import (
    DocVerificationResult,
    EligibilityResult,
    FraudCheckResult,
    ClaimSummaryResult,
)
from llm_config import get_llm


def document_verification_agent(state: dict) -> dict:
    llm = get_llm()
    context = {
        "documents_submitted": state.get("documents_submitted", []),
        "required_documents": state.get("required_documents", []),
    }
    prompt = f"""You are an insurance document verification specialist.
Determine whether ALL required documents have been submitted for this claim.

CLAIM CONTEXT (JSON):
{json.dumps(context)}

Compare documents_submitted against required_documents exactly.
List any missing documents. Be strict: a document is only "present" if it
literally appears in documents_submitted."""

    result: DocVerificationResult = llm.with_structured_output(
        DocVerificationResult
    ).invoke(prompt)

    return {"doc_verification": result.model_dump()}


def eligibility_check_agent(state: dict) -> dict:
    llm = get_llm()
    context = {
        "policy_status": state.get("policy_status", ""),
        "policy_start_date": state.get("policy_start_date", ""),
        "policy_end_date": state.get("policy_end_date", ""),
        "incident_date": state.get("incident_date", ""),
        "claim_type": state.get("claim_type", ""),
    }
    prompt = f"""You are an insurance policy eligibility officer.
Determine if this claim is eligible for payout based on the policy's status
and dates.

CLAIM CONTEXT (JSON):
{json.dumps(context)}

Rules to apply:
- If policy_status is not "active", the claim is NOT eligible.
- If incident_date falls outside the policy's start/end dates, it is NOT eligible.
- Otherwise, it IS eligible."""

    result: EligibilityResult = llm.with_structured_output(
        EligibilityResult
    ).invoke(prompt)

    return {"eligibility_check": result.model_dump()}


def fraud_detection_agent(state: dict) -> dict:
    llm = get_llm()
    context = {
        "claim_amount": state.get("claim_amount", 0),
        "policy_coverage_limit": state.get("policy_coverage_limit", 0),
        "claimant_claim_history": state.get("claimant_claim_history", ""),
        "claim_type": state.get("claim_type", ""),
        "incident_date": state.get("incident_date", ""),
        "submission_date": state.get("submission_date", ""),
    }
    prompt = f"""You are a fraud detection analyst for an insurance company.
Assess the fraud risk of this claim as "low", "medium", or "high".

CLAIM CONTEXT (JSON):
{json.dumps(context)}

Look for red flags such as:
- Claim amount unusually close to the policy coverage limit
- A pattern of frequent recent claims by this claimant
- A very short gap between the incident date and submission date
- Unusually high claim amounts relative to typical claims of this type

List every specific indicator you find."""

    result: FraudCheckResult = llm.with_structured_output(
        FraudCheckResult
    ).invoke(prompt)

    return {"fraud_check": result.model_dump()}


def claim_summary_agent(state: dict) -> dict:
    llm = get_llm()
    context = {
        "claimant_name": state.get("claimant_name", ""),
        "claim_type": state.get("claim_type", ""),
        "claim_amount": state.get("claim_amount", 0),
        "doc_all_present": state.get("doc_verification", {}).get("all_documents_present"),
        "missing_documents": state.get("doc_verification", {}).get("missing_documents"),
        "eligible": state.get("eligibility_check", {}).get("is_eligible"),
        "risk_level": state.get("fraud_check", {}).get("risk_level"),
        "fraud_indicators": state.get("fraud_check", {}).get("indicators"),
    }
    prompt = f"""You are a senior claims adjuster writing a final claim summary.
Combine the document check, eligibility check, and fraud check results
below into ONE decision.

CLAIM CONTEXT (JSON):
{json.dumps(context)}

Decision policy (apply strictly, in this order):
1. If documents are missing OR the claim is not eligible -> recommend "reject".
2. Else if fraud risk is "high" -> recommend "human_review".
3. Else if fraud risk is "medium" -> recommend "human_review".
4. Else if claim_amount > 50000 -> recommend "human_review" (high-value claims
   always need a manager's sign-off, even when everything else checks out).
5. Otherwise -> recommend "approve".

Write a concise, professional 3-5 sentence summary a claims officer could
read in 10 seconds, then give your recommended_decision and reasoning."""

    result: ClaimSummaryResult = llm.with_structured_output(
        ClaimSummaryResult
    ).invoke(prompt)

    return {
        "claim_summary": result.summary,
        "recommended_decision": result.recommended_decision,
        "decision_reasoning": result.decision_reasoning,
    }


def human_approval_agent(state: dict) -> dict:
    payload = interrupt(
        {
            "message": "This claim requires human review before it can proceed.",
            "claim_id": state.get("claim_id"),
            "claim_summary": state.get("claim_summary"),
            "recommended_decision": state.get("recommended_decision"),
            "decision_reasoning": state.get("decision_reasoning"),
        }
    )
    human_decision = payload.get("decision")
    human_feedback = payload.get("feedback", "")

    final_decision = "approved" if human_decision == "approve" else "rejected"

    return {
        "human_decision": human_decision,
        "human_feedback": human_feedback,
        "final_decision": final_decision,
    }


def auto_approve_node(state: dict) -> dict:
    return {"final_decision": "approved"}


def auto_reject_node(state: dict) -> dict:
    return {"final_decision": "rejected"}


if __name__ == "__main__":
    from test_cases import TEST_CASES

    doc_output = document_verification_agent(
        TEST_CASES["2. Missing required documents -> Reject"]
    )
    print(doc_output)

    eligibility_output = eligibility_check_agent(
        TEST_CASES["4. Expired policy -> Reject"]
    )
    print(eligibility_output)

    fraud_output = fraud_detection_agent(
        TEST_CASES["3. Suspicious claim amount -> Human Review"]
    )
    print(fraud_output)

    happy_claim = TEST_CASES["1. Complete claim, valid docs -> Auto Approve"]
    happy_claim_full_state = dict(happy_claim)
    happy_claim_full_state["doc_verification"] = document_verification_agent(happy_claim)["doc_verification"]
    happy_claim_full_state["eligibility_check"] = eligibility_check_agent(happy_claim)["eligibility_check"]
    happy_claim_full_state["fraud_check"] = fraud_detection_agent(happy_claim)["fraud_check"]
    summary_output = claim_summary_agent(happy_claim_full_state)
    print(summary_output)