"""
config.py
=========
WHY: Insurance is a regulated domain. Auditors and business stakeholders will
ask "why was this claim rejected?" -- the answer should trace back to a
documented rule here, not a hardcoded number buried in a function.

Keeping all business rules in ONE file also means: if the business changes
the fraud threshold from 60 to 70, we change ONE line, not hunt through
five agent files.
"""

# Documents required per policy type. Used by the Document Verification Agent.
REQUIRED_DOCUMENTS = {
    "health": ["claim_form", "id_proof", "hospital_bill", "medical_report"],
    "auto":   ["claim_form", "id_proof", "police_report", "repair_estimate"],
    "life":   ["claim_form", "id_proof", "death_certificate", "policy_document"],
}

# Fraud scoring thresholds (0-100 scale, produced by Fraud Detection Agent)
FRAUD_SCORE_HUMAN_REVIEW_THRESHOLD = 60   # >= this  -> force human review
FRAUD_SCORE_CAUTION_THRESHOLD = 30        # >= this  -> contributes to review, not auto-flag alone

# Any claim at or above this amount always goes to a human, regardless of
# fraud score - a common real-world "high value = extra scrutiny" rule.
HIGH_VALUE_CLAIM_THRESHOLD = 500_000

# A claim filed suspiciously soon after the policy started is a classic
# fraud red flag ("bought the policy just to claim on it immediately").
EARLY_CLAIM_WINDOW_DAYS = 15

# If claim_amount is >= this fraction of the coverage_limit, it's a red flag
# (claiming right up to the maximum payout is statistically more common in
# fraudulent claims).
NEAR_LIMIT_RATIO_THRESHOLD = 0.9

# LLM settings
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0