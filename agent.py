"""
NeuroStat Agent -- Gemini version (uses Google's free-tier API, no card required).

Ask a plain-English question about two groups of electrophysiology-style data,
and the agent chooses and runs the appropriate statistical test itself, then
explains its reasoning.

Usage:
    export GEMINI_API_KEY=your_key_here
    python agent.py
"""
import os
from google import genai
from google.genai import types
from tools.stats_tools import (
    check_normality,
    bootstrap_diff_means,
    independent_ttest,
    mann_whitney_u,
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

SYSTEM_PROMPT = """You are NeuroStat Agent, a careful statistical analysis assistant \
for neuroscience/electrophysiology data. When asked to compare two groups:

1. ALWAYS call check_normality on both groups first.
2. If both groups look normal, prefer independent_ttest. Otherwise, prefer \
bootstrap_diff_means or mann_whitney_u.
3. Never state a p-value or effect size you did not get from a tool call.
4. Always explain WHY you chose the test you used.
5. Report results in plain language a researcher could put straight into a lab notebook.
"""

# Gemini reads tool schemas directly from Python function signatures + docstrings.
TOOLS = [check_normality, bootstrap_diff_means, independent_ttest, mann_whitney_u]


def run_agent(user_question: str, group_a: list[float], group_b: list[float]) -> str:
    prompt = (
        f"{user_question}\n\n"
        f"group_a = {group_a}\n"
        f"group_b = {group_b}"
    )

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=TOOLS,
        ),
    )

    # Print every tool call the agent made along the way, for transparency
    for call in getattr(response, "automatic_function_calling_history", []) or []:
        for part in call.parts:
            if part.function_call:
                print(f"  [tool call] {part.function_call.name}({dict(part.function_call.args)})")
            if part.function_response:
                print(f"  [tool result] {part.function_response.name} -> {part.function_response.response}")

    return response.text


if __name__ == "__main__":
    # Synthetic example -- swap for a public dataset (e.g. Allen Institute) later
    mutant_epsc = [12.3, 14.1, 11.8, 15.2, 13.0, 12.7, 16.1, 13.5]
    wildtype_epsc = [18.2, 17.5, 19.0, 16.8, 18.9, 17.1, 19.5, 18.0]

    question = "Is the mean EPSC amplitude significantly different between the mutant and wild-type groups?"

    print(f"Question: {question}\n")
    answer = run_agent(question, mutant_epsc, wildtype_epsc)
    print(f"\nAgent's answer:\n{answer}")
