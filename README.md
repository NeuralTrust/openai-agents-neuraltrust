# openai-agents-neuraltrust

NeuralTrust **TrustGuard** guardrails and **TrustGate** LLM/MCP helpers for the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python).

- **TrustGuard**: Native `InputGuardrail`, `OutputGuardrail`, `ToolInputGuardrail`, `ToolOutputGuardrail`, and `CallModelInputFilter` (for `transform` PII/secret redaction) backed by `trustguard-sdk` (`AsyncTrustGuard`).
- **TrustGate**: One-line helpers for routing LLM traffic (`OpenAIProvider`) and MCP tools (`MCPServerStreamableHttp`) through TrustGate.

> Pick **one** product per route: TrustGate already evaluates traffic through TrustGuard at the gateway layer, so enabling both on the same route evaluates the same content twice.

## Installation

```bash
pip install openai-agents-neuraltrust
```

Requires Python 3.11+, `openai-agents>=0.20`, and `trustguard-sdk>=0.1.5`.

## Quick start: TrustGuard

```python
import asyncio
from agents import Agent, RunConfig, Runner, function_tool
from openai_agents_neuraltrust import (
    TrustGuardConfig,
    trustguard_input_guardrail,
    trustguard_model_input_filter,
    trustguard_output_guardrail,
    trustguard_tool_input_guardrail,
    trustguard_tool_output_guardrail,
)

tg = TrustGuardConfig(
    # Reads TRUSTGUARD_BASE_URL and TRUSTGUARD_API_KEY from env by default
    session_id="sess-123",
    consumer_id="alex@acme.com",
)

@function_tool(
    tool_input_guardrails=[trustguard_tool_input_guardrail(tg)],
    tool_output_guardrails=[trustguard_tool_output_guardrail(tg)],
)
def lookup_order(order_id: str) -> str:
    return f"Order {order_id}: shipped"

agent = Agent(
    name="Support Agent",
    instructions="Help customers with order status.",
    tools=[lookup_order],
    input_guardrails=[trustguard_input_guardrail(tg)],   # run_in_parallel=False by default
    output_guardrails=[trustguard_output_guardrail(tg)],
)

async def main() -> None:
    result = await Runner.run(
        agent,
        "Check order #42 for alex@acme.com",
        run_config=RunConfig(
            # Applies TrustGuard `transform` verdicts (DLP redaction) before the LLM call
            call_model_input_filter=trustguard_model_input_filter(tg),
        ),
    )
    print(result.final_output)

asyncio.run(main())
```

### What the input hooks evaluate

`trustguard_input_guardrail` and `trustguard_model_input_filter` send TrustGuard the whole
input: every user and assistant message, tool calls, and tool results. Other item types,
such as file search results, are sent too, but only data masking reads them. A `transform`
verdict is applied to every part it changes. If it cannot be applied, the filter raises
`TrustGuardBlockedError` (unless `fail_open=True`).

Agent `instructions` and the contents of inline images, audio and files are not evaluated.

## Quick start: TrustGate (LLM + MCP)

```python
import asyncio
from agents import Agent, RunConfig, Runner
from openai_agents_neuraltrust import trustgate_mcp_server, trustgate_provider

async def main() -> None:
    provider = trustgate_provider(
        base_url="https://<llm-host>/<application-slug>/v1",
        api_key="ag_...",
        disable_tracing=True,  # Prevents sending ag_... to OpenAI's tracing endpoint
    )
    mcp_server = trustgate_mcp_server(
        url="https://<mcp-host>/<application-slug>/mcp",
        api_key="ag_...",
    )

    async with mcp_server:
        agent = Agent(
            name="Enterprise Agent",
            model="gpt-4o-mini",
            instructions="Use the connected MCP tools when needed.",
            mcp_servers=[mcp_server],
        )
        result = await Runner.run(
            agent,
            "Summarize today's open tickets.",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)

asyncio.run(main())
```

### TrustGuard tool guardrails on MCP tools

To evaluate MCP tool calls and results with TrustGuard from your agent code, pass
`protocol="mcp"` to the tool guardrails and attach them to the MCP server. TrustGuard
then receives each call as an MCP JSON-RPC `tools/call` message, Activity records it as
`PROTOCOL: MCP`, and MCP detectors such as Indirect Prompt Injection run on tool results.

```python
from openai_agents_neuraltrust import (
    TrustGuardConfig,
    trustgate_mcp_server,
    trustguard_tool_input_guardrail,
    trustguard_tool_output_guardrail,
)

tg = TrustGuardConfig(session_id="sess-123")
mcp_server = trustgate_mcp_server(
    url="https://<mcp-host>/<application-slug>/mcp",
    api_key="ag_...",
    tool_input_guardrails=[trustguard_tool_input_guardrail(tg, protocol="mcp")],
    tool_output_guardrails=[trustguard_tool_output_guardrail(tg, protocol="mcp")],
)
```

See [`examples/trustgate_agent.py`](examples/trustgate_agent.py).

## Documentation

Full guide: [docs.neuraltrust.ai/integrations/openai-agents-sdk](https://docs.neuraltrust.ai/integrations/openai-agents-sdk)

## License

MIT — see [LICENSE](LICENSE).
