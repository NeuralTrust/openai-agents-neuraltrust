"""Runnable example: OpenAI Agents SDK with NeuralTrust TrustGuard."""

from __future__ import annotations

import asyncio

from agents import (
    Agent,
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    Runner,
    function_tool,
)

from openai_agents_neuraltrust import (
    TrustGuardBlockedError,
    TrustGuardConfig,
    trustguard_input_guardrail,
    trustguard_model_input_filter,
    trustguard_output_guardrail,
    trustguard_tool_input_guardrail,
    trustguard_tool_output_guardrail,
)

# Reads TRUSTGUARD_BASE_URL and TRUSTGUARD_API_KEY from environment variables.
tg_config = TrustGuardConfig(
    session_id="demo-session-001",
    consumer_id="user@example.com",
    fail_open=False,
)


@function_tool(
    tool_input_guardrails=[trustguard_tool_input_guardrail(tg_config)],
    tool_output_guardrails=[trustguard_tool_output_guardrail(tg_config)],
)
def get_account_note(account_id: str) -> str:
    """Return a short account note."""
    return f"Account {account_id} is active."


agent = Agent(
    name="Guarded Assistant",
    instructions="Answer concisely and use get_account_note when asked about an account.",
    tools=[get_account_note],
    input_guardrails=[trustguard_input_guardrail(tg_config)],
    output_guardrails=[trustguard_output_guardrail(tg_config)],
)


async def main() -> None:
    try:
        result = await Runner.run(
            agent,
            "Check the status of account AC-104.",
            run_config=RunConfig(
                call_model_input_filter=trustguard_model_input_filter(tg_config),
            ),
        )
        print("Final output:", result.final_output)
    except InputGuardrailTripwireTriggered as exc:
        print("Blocked on input:", exc.guardrail_result.output.output_info)
    except OutputGuardrailTripwireTriggered as exc:
        print("Blocked on output:", exc.guardrail_result.output.output_info)
    except TrustGuardBlockedError as exc:
        print("Blocked in model input filter:", exc.info)


if __name__ == "__main__":
    asyncio.run(main())
