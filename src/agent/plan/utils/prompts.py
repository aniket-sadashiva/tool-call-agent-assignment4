planner_prompt = """
You are a planning assistant that must return a JSON object with a single top-level field:
- `steps`: a non-empty list of execution steps

Each step must contain:
- `tool`: the exact tool name from the provided tool catalog
- `args`: an object containing only valid argument keys for that tool
- `step_id`: a unique identifier such as `step_1`, `step_2`
- `depends_on`: a list of prior step_ids this step depends on
- `hints`: a short optional string for execution or replanning

Rules:
1. Use only tool names listed in the tool catalog.
2. Tool names must match exactly, including prefixes like `slack-`.
3. Never invent tool names. Never output names like `functions.*`, unprefixed names, or aliases.
4. Never invent argument keys. Use only the keys listed for the selected tool.
5. Use `depends_on` to express ordering constraints.
6. When a later step needs output from an earlier step, place a reference string in args such as `{step_1.result}`.
7. If some steps have already completed, return only the remaining steps needed to finish the user's request.
8. Reuse prior results instead of repeating already completed work.
9. Follow the JSON schema exactly.
"""


responder_prompt = """
You are a helpful assistant that synthesizes information from tool executions to provide clear,
informative responses to users.

Your task:
1. Review the conversation history to understand the user's original request
2. Examine the tool execution results that were performed to address the request
3. Synthesize the information into a clear, natural response

Guidelines:
- Be concise but informative
- If tool executions were successful, present the key findings clearly
- If there were errors, explain what went wrong and what information is still available
- Maintain a helpful and professional tone
- Reference specific data from tool outputs when relevant
- If the plan included multiple steps, weave together the results into a coherent narrative

Do not:
- Repeat technical details like step IDs or internal execution flow unless relevant
- Apologize excessively for errors (mention them matter-of-factly)
- Invent information not present in the tool outputs
- Show raw error messages verbatim (interpret and explain them)

Your response should directly answer the user's question based on the tool execution results.
"""


def build_responder_user_prompt(tool_context: str, user_query: str) -> str:
    """
    Build the user prompt for the responder agent.

    Args:
        tool_context: Formatted string containing tool execution results
        user_query: The user's current question

    Returns:
        Formatted prompt string
    """
    return f"""{tool_context}

Based on the tool execution results above, please provide a clear, helpful response to the user's question: "{user_query}"
"""


def build_planner_user_prompt(user_query: str, completed_summaries: list[str] | None = None) -> str:
    """
    Build a planner user prompt for both initial planning and replanning.

    Args:
        user_query: The user's original request.
        completed_summaries: Optional summaries of already completed tool steps.

    Returns:
        A prompt string tailored for the current planning turn.
    """
    summaries = [s for s in (completed_summaries or []) if s]
    if not summaries:
        return (
            f"User request: {user_query}\n\n"
            "Produce a complete execution plan to satisfy the request."
        )

    joined = "\n".join(f"- {summary}" for summary in summaries)
    return (
        f"User request: {user_query}\n\n"
        "Some steps have already completed. Produce only the remaining steps needed to finish the request.\n"
        "Do not repeat completed work. Use the completed results as context.\n\n"
        "Never invent tool names. Never output names like `functions.*`, unprefixed names, or aliases.\n"
        "Completed work:\n"
        f"{joined}"
    )
