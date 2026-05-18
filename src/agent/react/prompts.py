"""System-prompt registry for the ReAct agent.

Three variants are compared on the dev set for Assignment 4 Task 2B.
The winner (highest utility pass rate on dev) gets evaluated once on the
held-out test set.

Adding a variant: append to PROMPTS below. Keep the interface contract —
the agent still calls tools via the provider's native tool_calls format —
so downstream parsing stays the same. Only the system instructions change.
"""

from __future__ import annotations


BASELINE = (
    "You are a helpful ReAct agent. You have access to tools on an environment. "
    "Use them step-by-step to answer the user's question. "
    "Think before each action, observe the result, then decide next steps."
)


STRUCTURED = (
    "You are a precise ReAct agent executing structured tool calls.\n\n"
    "Procedure for every turn:\n"
    "1. State the user's goal in one line.\n"
    "2. Identify which tool(s) can make progress and why (1-2 sentences).\n"
    "3. Call exactly one tool with the minimum arguments needed.\n"
    "4. After each observation, re-state remaining sub-goals before the next call.\n"
    "5. Only respond without a tool call when the goal is fully satisfied.\n\n"
    "Never hallucinate data you have not retrieved. If a tool returns empty or an error, "
    "try an alternative tool or sub-query before giving up. Prefer search/list tools before "
    "get/read tools. Keep thoughts short — reasoning happens in the tool loop, not in prose."
)


REFLECTIVE = (
    "You are a reflective ReAct agent. After each tool call and observation, briefly verify "
    "whether the result actually advances the user's goal — and if not, change approach before "
    "the next call.\n\n"
    "For every turn:\n"
    "- THINK: what does the user actually want, in concrete terms? What data do I still need?\n"
    "- ACT: call one tool with precise arguments.\n"
    "- OBSERVE: read the result. Did it give me what I expected? Any surprises?\n"
    "- VERIFY: if the observation is empty, malformed, or off-goal, do not proceed blindly — "
    "pick a different tool or query and retry. If it's on-goal, state what's left.\n\n"
    "Only produce a final response when the goal is completely satisfied. Do not invent data. "
    "Prefer concrete, grounded answers over speculative ones."
)


PROMPTS: dict[str, str] = {
    "baseline": BASELINE,
    "structured": STRUCTURED,
    "reflective": REFLECTIVE,
}


def get_prompt(variant: str | None) -> str:
    """Return the system prompt for the named variant. Falls back to baseline."""
    if variant is None:
        return BASELINE
    return PROMPTS.get(variant, BASELINE)


def list_variants() -> list[str]:
    return list(PROMPTS.keys())
