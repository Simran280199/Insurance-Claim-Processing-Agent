"""
app.py
======
WHY st.session_state matters here:
Streamlit re-runs this entire script top-to-bottom on every button click.
That means normal Python variables don't survive between interactions --
if we stored "is the graph paused?" in a plain variable, it would reset
to False on the very next click. `st.session_state` is a dict that DOES
persist across reruns (scoped to the browser session), so we use it to
remember:
  - the LangGraph `config` (thread_id) for the in-progress claim
  - whether we're currently waiting on a human decision
  - the interrupt payload to render in the approval form
  - the final result, once the graph reaches END

NOTE ON STATE CONTRACT:
The graph's state schema lives in schemas.ClaimState. Every key we put into
initial_state below must match that TypedDict, or the agents that read
state.get("some_key") will silently fall back to an empty default instead
of erroring -- which is a much nastier bug to track down. Keep this file
and schemas.py in sync.

Run with:  streamlit run app.py
"""

import streamlit as st
from datetime import date

from langgraph.types import Command
from graph import claim_graph
from config import REQUIRED_DOCUMENTS
from llm_config import has_real_llm_configured

st.set_page_config(page_title="Insurance Claim Processing Agent", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "config" not in st.session_state:
    st.session_state.config = None
if "awaiting_human" not in st.session_state:
    st.session_state.awaiting_human = False
if "interrupt_payload" not in st.session_state:
    st.session_state.interrupt_payload = None
if "final_result" not in st.session_state:
    st.session_state.final_result = None

st.title("🛡️ Insurance Claim Processing Agent")
st.caption("Built with LangGraph — parallel verification, fraud detection, and human-in-the-loop review.")


def _claim_history_text(prior_claims_count: int) -> str:
    """fraud_detection_agent expects a free-text 'claimant_claim_history'
    field (it's fed straight into an LLM prompt), not a raw integer. We
    still collect a simple number in the UI for a nicer input widget, then
    translate it here."""
    if prior_claims_count == 0:
        return "No prior claims filed by this policyholder."
    if prior_claims_count == 1:
        return "1 prior claim filed by this policyholder."
    return f"{prior_claims_count} prior claims filed by this policyholder."


PRESETS = {
    "-- Fill manually --": None,
    "1) Complete claim, valid docs (expect Auto-Approve)": dict(
        claim_id="CLM-1001", claimant_name="Aarav Sharma", policy_number="POL-H-001",
        claim_type="health", policy_status="active", policy_start_date=date(2023, 1, 1),
        policy_end_date=date(2026, 12, 31), policy_coverage_limit=200000, incident_date=date(2026, 5, 10),
        submission_date=date(2026, 5, 12), claim_amount=25000,
        claim_description="Hospitalized for appendicitis surgery and recovery for four days.",
        documents_submitted=["claim_form", "id_proof", "hospital_bill", "medical_report"], prior_claims_count=0,
    ),
    "2) Missing required documents (expect Auto-Reject)": dict(
        claim_id="CLM-1002", claimant_name="Priya Verma", policy_number="POL-A-002",
        claim_type="auto", policy_status="active", policy_start_date=date(2022, 6, 1),
        policy_end_date=date(2027, 6, 1), policy_coverage_limit=300000, incident_date=date(2026, 6, 1),
        submission_date=date(2026, 6, 3), claim_amount=45000,
        claim_description="Car collided with a divider on the highway during heavy rain.",
        documents_submitted=["claim_form", "id_proof"], prior_claims_count=1,
    ),
    "3) Suspicious claim amount (expect Human Review)": dict(
        claim_id="CLM-1003", claimant_name="Rohan Gupta", policy_number="POL-H-003",
        claim_type="health", policy_status="active", policy_start_date=date(2020, 1, 1),
        policy_end_date=date(2027, 1, 1), policy_coverage_limit=100000, incident_date=date(2026, 4, 20),
        submission_date=date(2026, 4, 21), claim_amount=90000,
        claim_description="Treatment.",
        documents_submitted=["claim_form", "id_proof", "hospital_bill", "medical_report"], prior_claims_count=4,
    ),
    "4) Expired policy (expect Auto-Reject)": dict(
        claim_id="CLM-1004", claimant_name="Sana Khan", policy_number="POL-L-004",
        claim_type="life", policy_status="expired", policy_start_date=date(2015, 1, 1),
        policy_end_date=date(2024, 1, 1), policy_coverage_limit=1000000, incident_date=date(2026, 3, 15),
        submission_date=date(2026, 3, 18), claim_amount=500000,
        claim_description="Claim filed by nominee following the policyholder's passing.",
        documents_submitted=["claim_form", "id_proof", "death_certificate", "policy_document"], prior_claims_count=0,
    ),
    "5) High-value claim, valid docs (expect Human Review)": dict(
        claim_id="CLM-1005", claimant_name="Vikram Singh", policy_number="POL-L-005",
        claim_type="life", policy_status="active", policy_start_date=date(2010, 1, 1),
        policy_end_date=date(2030, 1, 1), policy_coverage_limit=2000000, incident_date=date(2026, 2, 1),
        submission_date=date(2026, 2, 5), claim_amount=800000,
        claim_description="Claim filed by nominee following the policyholder's passing due to illness.",
        documents_submitted=["claim_form", "id_proof", "death_certificate", "policy_document"], prior_claims_count=0,
    ),
}

with st.sidebar:
    st.header("Quick Demo Scenarios")
    preset_name = st.selectbox("Load an example test case", list(PRESETS.keys()))
    preset = PRESETS[preset_name]
    st.markdown("---")
    if has_real_llm_configured():
        st.success("✅ OPENAI_API_KEY detected — using real GPT-4o-mini.")
    else:
        st.warning(
            "⚠️ No OPENAI_API_KEY found — falling back to a deterministic "
            "Demo LLM so you can still exercise the full graph."
        )

# ---------------------------------------------------------------------------
# Claim intake form
# ---------------------------------------------------------------------------
st.subheader("1. Submit a Claim")

with st.form("claim_form"):
    col1, col2 = st.columns(2)
    with col1:
        claim_id = st.text_input("Claim ID", value=preset["claim_id"] if preset else "CLM-2001")
        claimant_name = st.text_input("Claimant Name", value=preset["claimant_name"] if preset else "")
        policy_number = st.text_input("Policy Number", value=preset["policy_number"] if preset else "")
        claim_type = st.selectbox(
            "Claim / Policy Type", list(REQUIRED_DOCUMENTS.keys()),
            index=list(REQUIRED_DOCUMENTS.keys()).index(preset["claim_type"]) if preset else 0,
        )
        policy_status = st.selectbox(
            "Policy Status", ["active", "expired", "lapsed"],
            index=["active", "expired", "lapsed"].index(preset["policy_status"]) if preset else 0,
        )
        prior_claims_count = st.number_input(
            "Prior claims by this policyholder", min_value=0, step=1,
            value=preset["prior_claims_count"] if preset else 0,
        )
    with col2:
        policy_start_date = st.date_input("Policy Start Date", value=preset["policy_start_date"] if preset else date(2023, 1, 1))
        policy_end_date = st.date_input("Policy End Date", value=preset["policy_end_date"] if preset else date(2027, 1, 1))
        incident_date = st.date_input("Incident Date", value=preset["incident_date"] if preset else date.today())
        submission_date = st.date_input("Submission Date", value=preset["submission_date"] if preset else date.today())
        policy_coverage_limit = st.number_input("Coverage Limit (₹)", min_value=0, value=preset["policy_coverage_limit"] if preset else 100000)
        claim_amount = st.number_input("Claim Amount (₹)", min_value=0, value=preset["claim_amount"] if preset else 10000)

    claim_description = st.text_area(
        "Claim Description", value=preset["claim_description"] if preset else "",
        placeholder="Describe what happened... (currently for your own record-keeping — "
                     "no agent reads this field yet)",
    )

    required_docs = REQUIRED_DOCUMENTS.get(claim_type, [])
    st.markdown(f"**Upload Documents** (required for '{claim_type}': {required_docs})")

    if preset:
        # Demo presets don't have real files to attach -- we simulate
        # "submitted" status so the scenario still runs end-to-end, but we
        # say so explicitly rather than letting it look like a real upload.
        st.caption(
            "Demo scenario selected — document submission is simulated below. "
            "Pick '-- Fill manually --' above to test with real file uploads."
        )
        documents_submitted = list(preset["documents_submitted"])
        for doc_name in required_docs:
            status = "✅ attached (simulated)" if doc_name in documents_submitted else "❌ missing"
            st.write(f"- `{doc_name}` — {status}")
    else:
        # Real path: a document only counts as submitted if a file was
        # actually attached. document_verification_agent (agents.py) only
        # checks presence/naming, not file content -- this closes the "just
        # clicking a tag" gap, but it's still not OCR/content verification.
        uploaded_docs = {}
        for doc_name in required_docs:
            uploaded_docs[doc_name] = st.file_uploader(
                doc_name.replace("_", " ").title(),
                type=["pdf", "png", "jpg", "jpeg"],
                key=f"upload_{doc_name}",
            )
        documents_submitted = [name for name, f in uploaded_docs.items() if f is not None]

    submitted = st.form_submit_button("🚀 Process Claim")

# ---------------------------------------------------------------------------
# Run the graph when the form is submitted
# ---------------------------------------------------------------------------
if submitted:
    # Reset any previous run's state
    st.session_state.awaiting_human = False
    st.session_state.interrupt_payload = None
    st.session_state.final_result = None

    # Keys here must match schemas.ClaimState exactly -- see the docstring
    # at the top of this file.
    initial_state = {
        "claim_id": claim_id,
        "claimant_name": claimant_name,
        "policy_number": policy_number,
        "policy_status": policy_status,
        "policy_start_date": policy_start_date.isoformat(),
        "policy_end_date": policy_end_date.isoformat(),
        "claim_type": claim_type,
        "claim_amount": float(claim_amount),
        "policy_coverage_limit": float(policy_coverage_limit),
        "incident_date": incident_date.isoformat(),
        "submission_date": submission_date.isoformat(),
        "documents_submitted": documents_submitted,
        "required_documents": required_docs,
        "claimant_claim_history": _claim_history_text(int(prior_claims_count)),
    }

    config = {"configurable": {"thread_id": claim_id}}
    st.session_state.config = config

    with st.spinner("Running Document Verification, Eligibility Check, and Fraud Detection in parallel..."):
        result = claim_graph.invoke(initial_state, config=config)

    state_snapshot = claim_graph.get_state(config)
    if state_snapshot.next:
        # Graph paused on human_approval_agent's interrupt() call.
        st.session_state.awaiting_human = True
        st.session_state.interrupt_payload = result["__interrupt__"][0].value
    else:
        st.session_state.final_result = result

# ---------------------------------------------------------------------------
# Section 2: show parallel-check results as soon as we have them
# ---------------------------------------------------------------------------
if st.session_state.config and (st.session_state.awaiting_human or st.session_state.final_result):
    latest_state = claim_graph.get_state(st.session_state.config).values

    st.subheader("2. Parallel Agent Results")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**📄 Document Verification**")
        st.json(latest_state.get("doc_verification", {}))
    with c2:
        st.markdown("**✅ Eligibility Check**")
        st.json(latest_state.get("eligibility_check", {}))
    with c3:
        st.markdown("**🚩 Fraud Detection**")
        st.json(latest_state.get("fraud_check", {}))

    st.subheader("3. Claim Summary")
    st.info(latest_state.get("claim_summary", ""))
    st.caption(
        f"Recommended decision: **{latest_state.get('recommended_decision', 'n/a')}** — "
        f"{latest_state.get('decision_reasoning', '')}"
    )

# ---------------------------------------------------------------------------
# Section 3a: Human-in-the-loop approval screen
# ---------------------------------------------------------------------------
if st.session_state.awaiting_human:
    st.subheader("4. 🧑‍⚖️ Human Approval Required")
    payload = st.session_state.interrupt_payload
    st.warning(payload["message"])
    st.write(f"**Claim ID:** {payload['claim_id']}")
    st.write(f"**Recommended decision (from AI):** {payload['recommended_decision']}")
    st.write(f"**Reasoning:** {payload['decision_reasoning']}")

    with st.form("human_decision_form"):
        reviewer_notes = st.text_area("Reviewer notes")
        col_a, col_b = st.columns(2)
        approve_clicked = col_a.form_submit_button("✅ Approve Claim")
        reject_clicked = col_b.form_submit_button("❌ Reject Claim")

        if approve_clicked or reject_clicked:
            # THIS is where we RESUME the paused graph run with the human's
            # decision. human_approval_agent (agents.py) reads
            # payload.get("decision") and payload.get("feedback") -- these
            # keys must match exactly.
            decision_payload = {
                "decision": "approve" if approve_clicked else "reject",
                "feedback": reviewer_notes,
            }
            result = claim_graph.invoke(Command(resume=decision_payload), config=st.session_state.config)
            st.session_state.awaiting_human = False
            st.session_state.interrupt_payload = None
            st.session_state.final_result = result
            st.rerun()

# ---------------------------------------------------------------------------
# Section 3b: Final decision
# ---------------------------------------------------------------------------
if st.session_state.final_result:
    result = st.session_state.final_result
    st.subheader("5. Final Decision")

    final_decision = result.get("final_decision", "unknown")
    if final_decision == "approved":
        st.success(f"✅ FINAL STATUS: {final_decision.upper()}")
    else:
        st.error(f"❌ FINAL STATUS: {final_decision.upper()}")

    st.write(f"**AI recommended decision:** {result.get('recommended_decision', 'n/a')}")
    st.write(f"**AI reasoning:** {result.get('decision_reasoning', '')}")

    if result.get("human_decision") is not None:
        st.write(f"**Human decision:** {result.get('human_decision')}")
        if result.get("human_feedback"):
            st.write(f"**Reviewer notes:** {result.get('human_feedback')}")