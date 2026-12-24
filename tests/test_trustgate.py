"""Offline unit tests for TrustGate LLM provider and MCP server helpers."""

from __future__ import annotations

import pytest
from agents import RunConfig
from agents.mcp import MCPServerStreamableHttp
from agents.models.openai_provider import OpenAIProvider

from openai_agents_neuraltrust import (
    TrustGuardConfig,
    trustgate_mcp_server,
    trustgate_provider,
    trustguard_tool_input_guardrail,
    trustguard_tool_output_guardrail,
)


def test_trustgate_provider_configuration() -> None:
    provider = trustgate_provider(
        base_url="https://llm.neuraltrust.ai/my-app/v1",
        api_key="ag_test_key",
        gateway_slug="eu-private-gw",
        use_responses=True,
        default_headers={"X-Custom": "1"},
    )

    assert isinstance(provider, OpenAIProvider)
    assert provider._use_responses is True
    client = provider._get_client()
    assert str(client.base_url).rstrip("/") == "https://llm.neuraltrust.ai/my-app/v1"
    assert client.api_key == "ag_test_key"
    assert client.default_headers["X-AG-Gateway-Slug"] == "eu-private-gw"
    assert client.default_headers["X-Custom"] == "1"

    run_cfg = RunConfig(model_provider=provider, tracing_disabled=True)
    assert run_cfg.model_provider is provider


def test_trustgate_provider_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUSTGATE_LLM_BASE_URL", "https://llm.example/app/v1")
    monkeypatch.setenv("TRUSTGATE_API_KEY", "ag_env_key")
    monkeypatch.setenv("TRUSTGATE_GATEWAY_SLUG", "gw-slug")

    provider = trustgate_provider()
    client = provider._get_client()
    assert str(client.base_url).rstrip("/") == "https://llm.example/app/v1"
    assert client.api_key == "ag_env_key"
    assert client.default_headers["X-AG-Gateway-Slug"] == "gw-slug"


def test_trustgate_provider_missing_args_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRUSTGATE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("TRUSTGATE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="base_url"):
        trustgate_provider()
    with pytest.raises(ValueError, match="api_key"):
        trustgate_provider(base_url="https://llm.example/app/v1")


def test_trustgate_mcp_server_configuration() -> None:
    tg = TrustGuardConfig(base_url="https://tg.example", api_key="tgk_test")
    in_g = trustguard_tool_input_guardrail(tg)
    out_g = trustguard_tool_output_guardrail(tg)

    server = trustgate_mcp_server(
        url="https://mcp.neuraltrust.ai/my-app/mcp",
        api_key="ag_mcp_key",
        gateway_slug="priv-gw",
        headers={"X-Tenant": "acme"},
        name="acme-mcp",
        tool_input_guardrails=[in_g],
        tool_output_guardrails=[out_g],
    )

    assert isinstance(server, MCPServerStreamableHttp)
    assert server.name == "acme-mcp"
    assert server.params["url"] == "https://mcp.neuraltrust.ai/my-app/mcp"
    assert server.params["headers"]["X-AG-API-Key"] == "ag_mcp_key"
    assert server.params["headers"]["X-AG-Gateway-Slug"] == "priv-gw"
    assert server.params["headers"]["X-Tenant"] == "acme"
    assert server.tool_input_guardrails == [in_g]
    assert server.tool_output_guardrails == [out_g]


def test_trustgate_mcp_server_missing_args_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRUSTGATE_MCP_URL", raising=False)
    monkeypatch.delenv("TRUSTGATE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="url"):
        trustgate_mcp_server()
    with pytest.raises(ValueError, match="api_key"):
        trustgate_mcp_server(url="https://mcp.example/app/mcp")
