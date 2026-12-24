"""TrustGate LLM provider and MCP server helpers for OpenAI Agents SDK."""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any

from agents import (
    ToolInputGuardrail,
    ToolOutputGuardrail,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStreamableHttp, MCPServerStreamableHttpParams
from agents.models.openai_provider import OpenAIProvider
from openai import AsyncOpenAI


def trustgate_provider(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    gateway_slug: str | None = None,
    use_responses: bool = False,
    default_headers: dict[str, str] | None = None,
    disable_tracing: bool = False,
    **provider_kwargs: Any,
) -> OpenAIProvider:
    """Create an OpenAIProvider routed through NeuralTrust TrustGate.

    Args:
        base_url: TrustGate LLM Gateway URL, e.g.
            https://<llm-host>/<application-slug>/v1. Falls back to
            TRUSTGATE_LLM_BASE_URL.
        api_key: TrustGate application key (ag_...). Falls back to
            TRUSTGATE_API_KEY.
        gateway_slug: Optional private-deployment gateway slug sent as
            X-AG-Gateway-Slug. Falls back to TRUSTGATE_GATEWAY_SLUG.
        use_responses: Whether to use the OpenAI Responses API (/v1/responses).
            Defaults to False (Chat Completions /v1/chat/completions) for
            maximum upstream provider compatibility.
        default_headers: Additional HTTP headers attached to every LLM request.
        disable_tracing: If True, calls agents.set_tracing_disabled(True) so
            the SDK does not send the ag_... key to OpenAI's tracing endpoint.
            Alternatively pass RunConfig(tracing_disabled=True) or configure a
            separate OpenAI tracing export key.
        **provider_kwargs: Extra keyword arguments forwarded to OpenAIProvider.

    Returns:
        Configured OpenAIProvider ready for RunConfig(model_provider=...).
    """
    resolved_base_url = base_url or os.environ.get("TRUSTGATE_LLM_BASE_URL")
    resolved_api_key = api_key or os.environ.get("TRUSTGATE_API_KEY")
    resolved_slug = gateway_slug or os.environ.get("TRUSTGATE_GATEWAY_SLUG")

    if not resolved_base_url:
        raise ValueError(
            "TrustGate base_url is required "
            "(pass base_url or set TRUSTGATE_LLM_BASE_URL)."
        )
    if not resolved_api_key:
        raise ValueError(
            "TrustGate api_key is required "
            "(pass api_key or set TRUSTGATE_API_KEY)."
        )

    headers: dict[str, str] = dict(default_headers) if default_headers else {}
    if resolved_slug:
        headers["X-AG-Gateway-Slug"] = resolved_slug

    client = AsyncOpenAI(
        base_url=resolved_base_url,
        api_key=resolved_api_key,
        default_headers=headers or None,
    )

    if disable_tracing:
        set_tracing_disabled(True)

    return OpenAIProvider(
        openai_client=client,
        use_responses=use_responses,
        **provider_kwargs,
    )


def trustgate_mcp_server(
    *,
    url: str | None = None,
    api_key: str | None = None,
    gateway_slug: str | None = None,
    headers: dict[str, str] | None = None,
    name: str = "trustgate",
    cache_tools_list: bool = True,
    timeout: timedelta | float | None = None,
    sse_read_timeout: timedelta | float | None = None,
    tool_input_guardrails: list[ToolInputGuardrail[Any]] | None = None,
    tool_output_guardrails: list[ToolOutputGuardrail[Any]] | None = None,
    **server_kwargs: Any,
) -> MCPServerStreamableHttp:
    """Create an MCPServerStreamableHttp pointing at TrustGate MCP Gateway.

    Authenticates with X-AG-API-Key: <api_key> (and optional X-AG-Gateway-Slug
    for private deployments).

    Args:
        url: TrustGate MCP Gateway URL ending in /mcp, e.g.
            https://<mcp-host>/<application-slug>/mcp. Falls back to
            TRUSTGATE_MCP_URL.
        api_key: TrustGate application key (ag_...). Falls back to
            TRUSTGATE_API_KEY.
        gateway_slug: Optional private-deployment gateway slug sent as
            X-AG-Gateway-Slug. Falls back to TRUSTGATE_GATEWAY_SLUG.
        headers: Extra HTTP headers merged with the TrustGate auth headers.
        name: Logical server name shown in logs and traces.
        cache_tools_list: Cache list_tools() results between turns.
        timeout: Optional HTTP request timeout.
        sse_read_timeout: Optional SSE stream read timeout.
        tool_input_guardrails: Optional ToolInputGuardrail list applied to
            every tool exposed by this MCP server.
        tool_output_guardrails: Optional ToolOutputGuardrail list applied to
            every tool exposed by this MCP server.
        **server_kwargs: Extra keyword arguments forwarded to
            MCPServerStreamableHttp.

    Returns:
        Configured MCPServerStreamableHttp instance.
    """
    resolved_url = url or os.environ.get("TRUSTGATE_MCP_URL")
    resolved_api_key = api_key or os.environ.get("TRUSTGATE_API_KEY")
    resolved_slug = gateway_slug or os.environ.get("TRUSTGATE_GATEWAY_SLUG")

    if not resolved_url:
        raise ValueError(
            "TrustGate MCP url is required (pass url or set TRUSTGATE_MCP_URL)."
        )
    if not resolved_api_key:
        raise ValueError(
            "TrustGate api_key is required "
            "(pass api_key or set TRUSTGATE_API_KEY)."
        )

    merged_headers: dict[str, str] = dict(headers) if headers else {}
    merged_headers.setdefault("X-AG-API-Key", resolved_api_key)
    if resolved_slug:
        merged_headers.setdefault("X-AG-Gateway-Slug", resolved_slug)

    params: MCPServerStreamableHttpParams = {
        "url": resolved_url,
        "headers": merged_headers,
    }
    if timeout is not None:
        params["timeout"] = timeout
    if sse_read_timeout is not None:
        params["sse_read_timeout"] = sse_read_timeout

    return MCPServerStreamableHttp(
        params=params,
        name=name,
        cache_tools_list=cache_tools_list,
        tool_input_guardrails=tool_input_guardrails,
        tool_output_guardrails=tool_output_guardrails,
        **server_kwargs,
    )
