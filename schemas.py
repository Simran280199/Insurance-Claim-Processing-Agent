from typing import TypedDict, List, Optional, Literal
from pydantic import BaseModel, Field


class DocVerificationResult(BaseModel):
    all_documents_present: bool = Field(
        description="True only if every required document was submitted"
    )
    missing_documents: List[str] = Field(
        default_factory=list,
        description="List of required documents that are missing"
    )
    reasoning: str = Field(
        description="Short explanation of the verification decision"
    )


class EligibilityResult(BaseModel):
    is_eligible: bool = Field(
        description="True if the policy is active, in-force, and covers this claim type"
    )
    reasoning: str = Field(
        description="Short explanation referencing policy status, dates, and coverage"
    )


class FraudCheckResult(BaseModel):
    risk_level: Literal["low", "medium", "high"] = Field(
        description="Overall fraud risk assessment"
    )
    indicators: List[str] = Field(
        default_factory=list,
        description="Specific red flags found, e.g. 'claim amount near policy limit'"
    )
    reasoning: str = Field(
        description="Short explanation of why this risk level was assigned"
    )


class ClaimSummaryResult(BaseModel):
    summary: str = Field(
        description="A concise 3-5 sentence human-readable claim summary for a claims officer"
    )
    recommended_decision: Literal["approve", "reject", "human_review"] = Field(
        description="The recommended next action based on all checks performed"
    )
    decision_reasoning: str = Field(
        description="Why this recommendation was made, referencing the other checks"
    )


class ClaimState(TypedDict, total=False):
    claim_id: str
    claimant_name: str
    policy_number: str
    policy_status: str
    policy_start_date: str
    policy_end_date: str
    claim_type: str
    claim_amount: float
    policy_coverage_limit: float
    incident_date: str
    submission_date: str
    documents_submitted: List[str]
    required_documents: List[str]
    claimant_claim_history: str

    doc_verification: dict
    eligibility_check: dict
    fraud_check: dict

    claim_summary: str
    recommended_decision: str
    decision_reasoning: str

    final_decision: str
    human_decision: Optional[str]
    human_feedback: Optional[str]


if __name__ == "__main__":
    example = DocVerificationResult(
        all_documents_present=False,
        missing_documents=["police_report"],
        reasoning="Police report was not submitted."
    )
    print(example)

    eligibility_example = EligibilityResult(
        is_eligible=False,
        reasoning="Policy status is expired."
    )
    print(eligibility_example)

    fraud_example = FraudCheckResult(
        risk_level="high",
        indicators=["Claim amount near policy limit", "3 claims in 6 months"],
        reasoning="Multiple red flags detected."
    )
    print(fraud_example)

    summary_example = ClaimSummaryResult(
        summary="Claim looks routine and complete.",
        recommended_decision="approve",
        decision_reasoning="All checks passed."
    )
    print(summary_example)

    demo_state: ClaimState = {"claim_id": "CLM-TEST", "claim_amount": 1000}
    demo_state["doc_verification"] = example.model_dump()
    print(demo_state)