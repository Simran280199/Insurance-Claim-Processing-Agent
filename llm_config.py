import os
import json
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gpt-4o-mini"


def has_real_llm_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def get_llm(temperature: float = 0.0):
    if has_real_llm_configured():
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=MODEL_NAME, temperature=temperature)
    else:
        return DemoLLM()


class _StructuredDemoRunnable:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, prompt):
        text = prompt if isinstance(prompt, str) else str(prompt)
        data = _demo_reasoning(self.schema.__name__, text)
        return self.schema(**data)


class DemoLLM:
    def with_structured_output(self, schema):
        return _StructuredDemoRunnable(schema)


def _demo_reasoning(schema_name: str, prompt_text: str) -> dict:
    ctx = _extract_context(prompt_text)
    if schema_name == "DocVerificationResult":
        return _demo_doc_verification(ctx)
    if schema_name == "EligibilityResult":
        return _demo_eligibility(ctx)
    if schema_name == "FraudCheckResult":
        return _demo_fraud(ctx)
    if schema_name == "ClaimSummaryResult":
        return _demo_summary(ctx)
    raise ValueError(f"No demo reasoning implemented for schema: {schema_name}")


def _demo_doc_verification(ctx: dict) -> dict:
    missing = [d for d in ctx["required_documents"] if d not in ctx["documents_submitted"]]
    return {
        "all_documents_present": len(missing) == 0,
        "missing_documents": missing,
        "reasoning": (
            "All required documents were submitted."
            if not missing else
            f"Missing required document(s): {', '.join(missing)}."
        ),
    }


def _demo_eligibility(ctx: dict) -> dict:
    status = ctx["policy_status"].lower()
    eligible = status == "active"
    return {
        "is_eligible": eligible,
        "reasoning": (
            f"Policy status is '{status}', so the claim is "
            f"{'covered under an active policy.' if eligible else 'not eligible because the policy is not active.'}"
        ),
    }


def _demo_fraud(ctx: dict) -> dict:
    indicators = []
    amount = ctx["claim_amount"]
    limit = ctx["policy_coverage_limit"] or 1
    ratio = amount / limit if limit else 0

    if ratio >= 0.9:
        indicators.append("Claim amount is at or near the policy coverage limit")
    if any(k in ctx["claimant_claim_history"].lower() for k in ["multiple", "3 claims", "several"]):
        indicators.append("Claimant has an unusually high recent claim frequency")
    if amount > 50000:
        indicators.append("Claim amount is high in absolute terms")

    if len(indicators) >= 2:
        risk = "high"
    elif len(indicators) == 1:
        risk = "medium"
    else:
        risk = "low"

    return {
        "risk_level": risk,
        "indicators": indicators,
        "reasoning": "No unusual patterns detected." if not indicators else "Flagged due to: " + "; ".join(indicators),
    }


def _demo_summary(ctx: dict) -> dict:
    doc_ok = ctx["doc_all_present"]
    eligible = ctx["eligible"]
    risk = ctx["risk_level"]
    amount = ctx["claim_amount"]

    if not doc_ok or not eligible:
        decision = "reject"
        reason = "Automatic rejection: " + (
            "required documents are missing" if not doc_ok else "policy is not eligible/active"
        )
    elif risk == "high" or amount > 50000:
        decision = "human_review"
        reason = "Escalated to human review due to " + (
            "high fraud risk indicators" if risk == "high" else "high claim value requiring manager sign-off"
        )
    elif risk == "medium":
        decision = "human_review"
        reason = "Escalated to human review due to medium fraud risk indicators"
    else:
        decision = "approve"
        reason = "All checks passed: documents complete, policy eligible, low fraud risk, amount within auto-approval threshold."

    summary = (
        f"Claim for {ctx['claimant_name']} ({ctx['claim_type']}, amount {amount}) reviewed. "
        f"Documents: {'complete' if doc_ok else 'incomplete'}. "
        f"Eligibility: {'eligible' if eligible else 'not eligible'}. Fraud risk: {risk}."
    )
    return {"summary": summary, "recommended_decision": decision, "decision_reasoning": reason}


def _extract_context(prompt_text: str) -> dict:
    start = prompt_text.find("{")
    end = prompt_text.rfind("}") + 1
    ctx = json.loads(prompt_text[start:end])
    ctx.setdefault("documents_submitted", [])
    ctx.setdefault("required_documents", [])
    ctx.setdefault("claimant_claim_history", "")
    ctx.setdefault("policy_status", "unknown")
    ctx.setdefault("claim_amount", 0)
    ctx.setdefault("policy_coverage_limit", 0)
    return ctx


if __name__ == "__main__":
    print("Real LLM configured:", has_real_llm_configured())

    llm = get_llm()
    print("LLM type:", type(llm).__name__)

    from schemas import EligibilityResult
    result = llm.with_structured_output(EligibilityResult).invoke(
        'CLAIM CONTEXT (JSON):\n{"policy_status": "active"}'
    )
    print(result)