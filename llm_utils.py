"""
llm_utils.py
============
WHY: Agents should never call `ChatOpenAI(...)` directly inside their
function body. That couples our business logic to one vendor's SDK and
makes offline testing impossible. Instead, every agent calls `get_llm()`
and calls `.invoke(prompt)` on whatever comes back.

If OPENAI_API_KEY is set        -> we return a real langchain ChatOpenAI model.
If OPENAI_API_KEY is NOT set    -> we return a MockLLM that gives sensible,
                                    deterministic, rule-based text so the
                                    whole graph can still be developed, run,
                                    and demoed end-to-end with zero cost and
                                    zero internet dependency.

This is exactly the kind of thing a 20-year data scientist builds on day 1
of any LLM project, because API keys/quotas/network are never guaranteed
to be available in every environment (CI pipelines, offline demos, etc.)
"""

import os
from config import LLM_MODEL, LLM_TEMPERATURE


class MockLLM:
    """A tiny stand-in for a real chat model. It doesn't understand language --
    it just returns a plausible-looking response so our GRAPH LOGIC can be
    exercised end-to-end without a real API key. Replace with a real LLM
    in production by simply setting the OPENAI_API_KEY environment variable.
    """

    class _Response:
        def __init__(self, content):
            self.content = content

    def invoke(self, prompt: str):
        text = prompt if isinstance(prompt, str) else str(prompt)
        lower = text.lower()

        # Extremely lightweight heuristics just so the mock's output
        # sounds contextually reasonable in the Streamlit demo.
        # NOTE: check the most specific / "latest stage" prompts FIRST,
        # since the claim_summary prompt contains "document", "eligib",
        # and "fraud" too (it references all three prior results).
        if "summarize" in lower or "summarization" in lower:
            content = ("Mock claim summary: this is a concise, human-readable "
                       "synthesis of the document, eligibility, and fraud "
                       "findings for this claim.")
        elif "verify" in lower and "document" in lower:
            content = ("Based on the submitted documents, this is a mock "
                       "verification note confirming the presence/absence "
                       "of required paperwork as listed above.")
        elif "eligib" in lower:
            content = ("Mock eligibility note: policy dates and coverage "
                       "limit were checked against the claim as summarized above.")
        elif "fraud" in lower:
            content = ("Mock fraud note: description was scanned for vague "
                       "language, inconsistent details, and timing red flags.")
        else:
            content = "Mock LLM response."
        return MockLLM._Response(content)


def get_llm():
    """Factory function every agent calls. Returns a real LLM if credentials
    are available, else a MockLLM so development/testing never blocks on
    external dependencies."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE, api_key=api_key)
    return MockLLM()