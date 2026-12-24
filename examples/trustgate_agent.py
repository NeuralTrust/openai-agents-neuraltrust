"""Runnable example: TrustGate LLM + MCP, with TrustGuard tool guardrails on MCP tools."""

from __future__ import annotations

import asyncio

from agents import Agent, RunConfig, Runner

from openai_agents_neuraltrust import (
    TrustGuardConfig,
    trustgate_mcp_server,
    trustgate_provider,
    trustguard_tool_input_guardrail,
    trustguard_tool_output_guardrail,
)


async def main() -> None:
    # Reads TRUSTGATE_LLM_BASE_URL, TRUSTGATE_MCP_URL, and TRUSTGATE_API_KEY
    # from env vars (optional TRUSTGATE_GATEWAY_SLUG for private deployments).
    provider = trustgate_provider(
        use_responses=False,
        disable_tracing=True,
    )
    # Reads TRUSTGUARD_BASE_URL and TRUSTGUARD_API_KEY from env vars.
    tg = TrustGuardConfig(session_id="trustgate-mcp-example")
    # protocol="mcp" evaluates MCP tool calls as JSON-RPC tools/call messages,
    # so Activity records them as PROTOCOL: MCP and MCP detectors
    # (e.g. Indirect Prompt Injection) run on tool results.
    mcp_server = trustgate_mcp_server(
        name="trustgate-tools",
        tool_input_guardrails=[trustguard_tool_input_guardrail(tg, protocol="mcp")],
        tool_output_guardrails=[trustguard_tool_output_guardrail(tg, protocol="mcp")],
    )

    async with mcp_server:
        agent = Agent(
            name="TrustGate Agent",
            model="gpt-4o-mini",
            instructions="Use available MCP tools to answer the user's request.",
            mcp_servers=[mcp_server],
        )
        result = await Runner.run(
            agent,
            "List the tools available to you.",
            run_config=RunConfig(
                model_provider=provider,
                tracing_disabled=True,
            ),
        )
        print("Final output:", result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
