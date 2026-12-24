"""TrustGuard guardrails and model input filter for OpenAI Agents SDK."""

from __future__ import annotations

import copy
import inspect
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    OutputGuardrail,
    RunContextWrapper,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolInputGuardrailData,
    ToolOutputGuardrail,
    ToolOutputGuardrailData,
)
from agents.exceptions import AgentsException
from agents.items import TResponseInputItem
from agents.run_config import CallModelData, CallModelInputFilter, ModelInputData
from trustguard import (
    STATUS_ALLOW,
    STATUS_BLOCK,
    STATUS_REPORT,
    STATUS_TRANSFORM,
    AsyncTrustGuard,
    GuardResponse,
)

STATUS_ASK = "ask"
STATUS_SKIP = "skip"

AskAction = Literal["block", "allow", "callback"]
ToolBlockBehavior = Literal["raise_exception", "reject_content"]
ContextResolver = Callable[[Any], str | None]
AskCallback = Callable[[GuardResponse, dict[str, Any]], Awaitable[bool] | bool]
ReportCallback = Callable[[GuardResponse, dict[str, Any]], Awaitable[None] | None]


class TrustGuardBlockedError(AgentsException):
    """Raised when TrustGuard blocks a request inside a model input filter."""

    def __init__(
        self,
        message: str,
        *,
        verdict: GuardResponse | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.verdict = verdict
        self.info = info or {}


@dataclass
class TrustGuardConfig:
    """Configuration for NeuralTrust TrustGuard guardrails.

    If client is not provided, an AsyncTrustGuard client is created lazily from
    base_url / api_key (falling back to TRUSTGUARD_BASE_URL and TRUSTGUARD_API_KEY).
    """

    base_url: str | None = None
    api_key: str | None = None
    timeout: float = 10.0
    client: AsyncTrustGuard | None = None
    fail_open: bool = False
    ask_action: AskAction = "block"
    on_ask: AskCallback | None = None
    on_report: ReportCallback | None = None
    protocol: str = "llm"
    tool_protocol: str = "llm"
    session_id: str | ContextResolver | None = None
    consumer_id: str | ContextResolver | None = None
    attributes: dict[str, Any] | None = None
    source_application: str = "openai-agents-sdk"
    block_message: str = "Blocked by TrustGuard policy."
    tool_block_behavior: ToolBlockBehavior = "reject_content"
    block_on_unapplied_transform: bool = False
    _resolved_client: AsyncTrustGuard | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def get_client(self) -> AsyncTrustGuard:
        """Return the configured AsyncTrustGuard client, creating it lazily."""
        if self.client is not None:
            return self.client
        if self._resolved_client is None:
            base_url = self.base_url or os.environ.get("TRUSTGUARD_BASE_URL")
            api_key = self.api_key or os.environ.get("TRUSTGUARD_API_KEY")
            if not base_url:
                raise ValueError(
                    "TrustGuard base_url is required "
                    "(pass base_url or set TRUSTGUARD_BASE_URL)."
                )
            if not api_key:
                raise ValueError(
                    "TrustGuard api_key is required "
                    "(pass api_key or set TRUSTGUARD_API_KEY)."
                )
            self._resolved_client = AsyncTrustGuard(
                base_url, api_key, timeout=self.timeout
            )
        return self._resolved_client


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _resolve_value(
    value: str | ContextResolver | None, context_obj: Any
) -> str | None:
    if callable(value):
        return value(context_obj)
    return value


def _build_attributes(
    config: TrustGuardConfig,
    *,
    agent: Any = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attrs: dict[str, Any] = copy.deepcopy(config.attributes) if config.attributes else {}
    source = attrs.setdefault("source", {})
    if isinstance(source, dict) and "application" not in source:
        source["application"] = config.source_application

    if agent is not None:
        model = getattr(agent, "model", None)
        if isinstance(model, str) and model:
            model_attr = attrs.setdefault("model", {})
            if isinstance(model_attr, dict) and "name" not in model_attr:
                model_attr["name"] = model

    if extra:
        for key, val in extra.items():
            if isinstance(val, dict) and isinstance(attrs.get(key), dict):
                attrs[key] = {**attrs[key], **val}
            else:
                attrs[key] = val
    return attrs


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("input_text") or part.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if content is None:
        return ""
    return _stringify_value(content)


def _extract_input_text(input_data: str | list[TResponseInputItem]) -> str:
    if isinstance(input_data, str):
        return input_data
    user_texts: list[str] = []
    all_texts: list[str] = []
    for item in input_data:
        if not isinstance(item, dict):
            all_texts.append(_stringify_value(item))
            continue
        text = _extract_content_text(item.get("content"))
        if not text:
            continue
        all_texts.append(text)
        if item.get("role") == "user":
            user_texts.append(text)
    if user_texts:
        return user_texts[-1]
    return "\n".join(all_texts)


def _stringify_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump_json") and callable(value.model_dump_json):
        return str(value.model_dump_json())
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


def _extract_mcp_content_text(container: Any) -> str | None:
    """Join the text items of an MCP ``content`` list, or None if absent."""
    if not isinstance(container, dict):
        return None
    content = container.get("content")
    if not isinstance(content, list):
        return None
    parts = [
        item["text"]
        for item in content
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    return "\n".join(parts) if parts else None


def _extract_transformed_text(transformed_payload: dict[str, Any] | None) -> str | None:
    if not isinstance(transformed_payload, dict):
        return None
    # MCP JSON-RPC response envelope: {"jsonrpc": "2.0", "result": {"content": [...]}}
    mcp_text = _extract_mcp_content_text(transformed_payload.get("result"))
    if mcp_text is not None:
        return mcp_text
    # Bare MCP CallToolResult: {"content": [{"type": "text", "text": "..."}]}
    if "jsonrpc" in transformed_payload or "content" in transformed_payload:
        mcp_text = _extract_mcp_content_text(transformed_payload)
        if mcp_text is not None:
            return mcp_text
    messages = transformed_payload.get("messages")
    if isinstance(messages, list) and messages:
        last_msg = messages[-1]
        if isinstance(last_msg, dict) and "content" in last_msg:
            return _extract_content_text(last_msg["content"])
    if isinstance(transformed_payload.get("input"), str):
        return transformed_payload["input"]
    return json.dumps(transformed_payload, ensure_ascii=False)


def _verdict_info(
    verdict: GuardResponse,
    *,
    stage: str,
    action_taken: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "stage": stage,
        "status": verdict.status,
        "action_taken": action_taken,
        "transformed_payload": verdict.transformed_payload,
        "findings": verdict.findings,
        "trace_id": verdict.trace_id,
        "request_id": verdict.request_id,
    }
    if extra:
        info.update(extra)
    return info


async def _evaluate_verdict_decision(
    verdict: GuardResponse,
    *,
    config: TrustGuardConfig,
    stage: str,
    meta: dict[str, Any],
    supports_transform: bool,
) -> tuple[Literal["allow", "block", "transform"], dict[str, Any]]:
    status = (verdict.status or STATUS_ALLOW).lower()

    if status == STATUS_BLOCK:
        return "block", _verdict_info(verdict, stage=stage, action_taken="block")

    if status == STATUS_ASK:
        if config.ask_action == "allow":
            return "allow", _verdict_info(verdict, stage=stage, action_taken="ask_allow")
        if config.ask_action == "callback" and config.on_ask is not None:
            approved = bool(await _maybe_await(config.on_ask(verdict, meta)))
            action = "ask_approved" if approved else "ask_denied"
            decision: Literal["allow", "block"] = "allow" if approved else "block"
            return decision, _verdict_info(verdict, stage=stage, action_taken=action)
        return "block", _verdict_info(verdict, stage=stage, action_taken="ask_block")

    if status == STATUS_TRANSFORM:
        if supports_transform and verdict.transformed_payload is not None:
            return "transform", _verdict_info(
                verdict, stage=stage, action_taken="transform"
            )
        if config.block_on_unapplied_transform:
            return "block", _verdict_info(
                verdict, stage=stage, action_taken="transform_blocked"
            )
        return "allow", _verdict_info(
            verdict, stage=stage, action_taken="transform_unapplied"
        )

    if status == STATUS_REPORT:
        if config.on_report is not None:
            await _maybe_await(config.on_report(verdict, meta))
        return "allow", _verdict_info(verdict, stage=stage, action_taken="report")

    if status == STATUS_SKIP:
        return "allow", _verdict_info(verdict, stage=stage, action_taken="skip")

    return "allow", _verdict_info(verdict, stage=stage, action_taken="allow")


def _apply_transformed_input(
    items: list[TResponseInputItem],
    transformed_payload: dict[str, Any],
) -> list[TResponseInputItem]:
    updated = copy.deepcopy(items)
    new_text = _extract_transformed_text(transformed_payload)
    if new_text is None:
        return updated

    for idx in range(len(updated) - 1, -1, -1):
        item = updated[idx]
        if not isinstance(item, dict):
            continue
        if item.get("role") == "user" and "content" in item:
            content = item["content"]
            if isinstance(content, str):
                item["content"] = new_text
                return updated
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        part["text"] = new_text
                        return updated
                item["content"] = new_text
                return updated

    if updated and isinstance(updated[-1], dict) and "content" in updated[-1]:
        updated[-1]["content"] = new_text
    return updated


def trustguard_input_guardrail(
    config: TrustGuardConfig,
    *,
    name: str = "trustguard_input",
    run_in_parallel: bool = False,
) -> InputGuardrail[Any]:
    """Create an OpenAI Agents SDK InputGuardrail backed by TrustGuard.

    Defaults to run_in_parallel=False so TrustGuard evaluates and can block
    malicious prompts before the model is invoked.
    """

    async def _guardrail(
        ctx: RunContextWrapper[Any],
        agent: Agent[Any],
        input_data: str | list[TResponseInputItem],
    ) -> GuardrailFunctionOutput:
        text = _extract_input_text(input_data)
        meta = {"stage": "input", "agent": getattr(agent, "name", "")}
        try:
            verdict = await config.get_client().guard(
                {"input": text},
                direction="input",
                protocol=config.protocol,
                session_id=_resolve_value(config.session_id, ctx),
                consumer_id=_resolve_value(config.consumer_id, ctx),
                attributes=_build_attributes(config, agent=agent),
            )
        except Exception as exc:
            return GuardrailFunctionOutput(
                output_info={
                    "stage": "input",
                    "status": "error",
                    "fail_open": config.fail_open,
                    "error": str(exc),
                },
                tripwire_triggered=not config.fail_open,
            )

        decision, info = await _evaluate_verdict_decision(
            verdict,
            config=config,
            stage="input",
            meta=meta,
            supports_transform=False,
        )
        return GuardrailFunctionOutput(
            output_info=info,
            tripwire_triggered=(decision == "block"),
        )

    return InputGuardrail(
        guardrail_function=_guardrail,
        name=name,
        run_in_parallel=run_in_parallel,
    )


def trustguard_output_guardrail(
    config: TrustGuardConfig,
    *,
    name: str = "trustguard_output",
) -> OutputGuardrail[Any]:
    """Create an OpenAI Agents SDK OutputGuardrail backed by TrustGuard.

    Sends the agent output as {"messages": [{"role": "assistant", "content": ...}]}
    with direction="output" so output-phase detectors (including Toxicity Detection
    and Custom Moderation) evaluate it.
    """

    async def _guardrail(
        ctx: RunContextWrapper[Any],
        agent: Agent[Any],
        agent_output: Any,
    ) -> GuardrailFunctionOutput:
        text = _stringify_value(agent_output)
        meta = {"stage": "output", "agent": getattr(agent, "name", "")}
        try:
            verdict = await config.get_client().guard(
                {"messages": [{"role": "assistant", "content": text}]},
                direction="output",
                protocol=config.protocol,
                session_id=_resolve_value(config.session_id, ctx),
                consumer_id=_resolve_value(config.consumer_id, ctx),
                attributes=_build_attributes(config, agent=agent),
            )
        except Exception as exc:
            return GuardrailFunctionOutput(
                output_info={
                    "stage": "output",
                    "status": "error",
                    "fail_open": config.fail_open,
                    "error": str(exc),
                },
                tripwire_triggered=not config.fail_open,
            )

        decision, info = await _evaluate_verdict_decision(
            verdict,
            config=config,
            stage="output",
            meta=meta,
            supports_transform=False,
        )
        return GuardrailFunctionOutput(
            output_info=info,
            tripwire_triggered=(decision == "block"),
        )

    return OutputGuardrail(guardrail_function=_guardrail, name=name)


Protocol = Literal["llm", "mcp"]


def _resolve_tool_protocol(config: TrustGuardConfig, protocol: Protocol | None) -> str:
    """Per-guardrail ``protocol`` wins; else fall back to ``config.tool_protocol``."""
    if protocol is not None:
        return protocol
    return config.tool_protocol


def _parse_mcp_arguments(raw_args: str) -> dict[str, Any]:
    """Return MCP ``tools/call`` arguments (always a JSON object)."""
    if not raw_args:
        return {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return {"raw": raw_args}
    if isinstance(parsed, dict):
        return parsed
    return {"raw": raw_args}


def _tool_block_output(
    behavior: ToolBlockBehavior,
    *,
    message: str,
    info: dict[str, Any],
) -> ToolGuardrailFunctionOutput:
    if behavior == "raise_exception":
        return ToolGuardrailFunctionOutput.raise_exception(output_info=info)
    return ToolGuardrailFunctionOutput.reject_content(message, output_info=info)


def trustguard_tool_input_guardrail(
    config: TrustGuardConfig,
    *,
    name: str = "trustguard_tool_input",
    block_behavior: ToolBlockBehavior | None = None,
    protocol: Protocol | None = None,
) -> ToolInputGuardrail[Any]:
    """Create a ToolInputGuardrail for function tools and local MCP servers.

    Args:
        config: Shared TrustGuard configuration.
        name: Guardrail name reported by the SDK.
        block_behavior: Override ``config.tool_block_behavior`` for this guardrail.
        protocol: ``"mcp"`` sends the call as an MCP JSON-RPC ``tools/call``
            request with ``protocol="mcp"`` (Activity shows ``PROTOCOL: MCP``).
            ``"llm"`` sends ``{"input": "<tool>(<args>)"}``. Defaults to
            ``config.tool_protocol`` (``"llm"``).
    """
    effective_behavior = block_behavior or config.tool_block_behavior
    effective_protocol = _resolve_tool_protocol(config, protocol)

    async def _guardrail(
        data: ToolInputGuardrailData,
    ) -> ToolGuardrailFunctionOutput:
        tool_name = data.context.tool_name
        raw_args = data.context.tool_arguments or ""
        try:
            parsed_args: Any = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError:
            parsed_args = raw_args

        payload: dict[str, Any]
        if effective_protocol == "mcp":
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": _parse_mcp_arguments(raw_args),
                },
            }
        else:
            payload_text = f"{tool_name}({raw_args})" if raw_args else tool_name
            payload = {"input": payload_text}
        meta = {
            "stage": "tool_input",
            "tool_name": tool_name,
            "agent": getattr(data.agent, "name", ""),
        }
        try:
            verdict = await config.get_client().guard(
                payload,
                direction="input",
                protocol=effective_protocol,
                session_id=_resolve_value(config.session_id, data.context),
                consumer_id=_resolve_value(config.consumer_id, data.context),
                attributes=_build_attributes(
                    config,
                    agent=data.agent,
                    extra={"tool": {"name": tool_name, "arguments": parsed_args}},
                ),
            )
        except Exception as exc:
            err_info = {
                "stage": "tool_input",
                "tool_name": tool_name,
                "status": "error",
                "fail_open": config.fail_open,
                "error": str(exc),
            }
            if config.fail_open:
                return ToolGuardrailFunctionOutput.allow(output_info=err_info)
            return _tool_block_output(
                effective_behavior,
                message=config.block_message,
                info=err_info,
            )

        decision, info = await _evaluate_verdict_decision(
            verdict,
            config=config,
            stage="tool_input",
            meta=meta,
            supports_transform=False,
        )
        info["tool_name"] = tool_name
        if decision == "block":
            return _tool_block_output(
                effective_behavior,
                message=config.block_message,
                info=info,
            )
        return ToolGuardrailFunctionOutput.allow(output_info=info)

    return ToolInputGuardrail(guardrail_function=_guardrail, name=name)


def trustguard_tool_output_guardrail(
    config: TrustGuardConfig,
    *,
    name: str = "trustguard_tool_output",
    block_behavior: ToolBlockBehavior | None = None,
    protocol: Protocol | None = None,
) -> ToolOutputGuardrail[Any]:
    """Create a ToolOutputGuardrail for function tools and local MCP servers.

    When TrustGuard returns a transform verdict, the redacted output is
    returned to the model via ToolGuardrailFunctionOutput.reject_content(...).

    Args:
        config: Shared TrustGuard configuration.
        name: Guardrail name reported by the SDK.
        block_behavior: Override ``config.tool_block_behavior`` for this guardrail.
        protocol: ``"mcp"`` sends the result as an MCP JSON-RPC ``tools/call``
            response with ``protocol="mcp"``, which enables MCP-specific
            detectors such as Indirect Prompt Injection. ``"llm"`` sends the
            output as an assistant message. Defaults to ``config.tool_protocol``
            (``"llm"``).
    """
    effective_behavior = block_behavior or config.tool_block_behavior
    effective_protocol = _resolve_tool_protocol(config, protocol)

    async def _guardrail(
        data: ToolOutputGuardrailData,
    ) -> ToolGuardrailFunctionOutput:
        tool_name = data.context.tool_name
        text = _stringify_value(data.output)
        meta = {
            "stage": "tool_output",
            "tool_name": tool_name,
            "agent": getattr(data.agent, "name", ""),
        }
        try:
            payload: dict[str, Any]
            if effective_protocol == "mcp":
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"content": [{"type": "text", "text": text}]},
                }
            else:
                payload = {"messages": [{"role": "assistant", "content": text}]}
            verdict = await config.get_client().guard(
                payload,
                direction="output",
                protocol=effective_protocol,
                session_id=_resolve_value(config.session_id, data.context),
                consumer_id=_resolve_value(config.consumer_id, data.context),
                attributes=_build_attributes(
                    config,
                    agent=data.agent,
                    extra={"tool": {"name": tool_name}},
                ),
            )
        except Exception as exc:
            err_info = {
                "stage": "tool_output",
                "tool_name": tool_name,
                "status": "error",
                "fail_open": config.fail_open,
                "error": str(exc),
            }
            if config.fail_open:
                return ToolGuardrailFunctionOutput.allow(output_info=err_info)
            return _tool_block_output(
                effective_behavior,
                message=config.block_message,
                info=err_info,
            )

        decision, info = await _evaluate_verdict_decision(
            verdict,
            config=config,
            stage="tool_output",
            meta=meta,
            supports_transform=True,
        )
        info["tool_name"] = tool_name

        if decision == "block":
            return _tool_block_output(
                effective_behavior,
                message=config.block_message,
                info=info,
            )
        if decision == "transform":
            redacted = _extract_transformed_text(verdict.transformed_payload)
            if redacted is not None:
                return ToolGuardrailFunctionOutput.reject_content(
                    redacted, output_info=info
                )
        return ToolGuardrailFunctionOutput.allow(output_info=info)

    return ToolOutputGuardrail(guardrail_function=_guardrail, name=name)


def trustguard_model_input_filter(config: TrustGuardConfig) -> CallModelInputFilter:
    """Create a CallModelInputFilter for RunConfig(call_model_input_filter=...).

    Unlike InputGuardrail, call_model_input_filter can rewrite the model input
    before each LLM call, allowing TrustGuard transform verdicts (such as DLP
    PII/secret redaction) to take effect natively.
    """

    async def _filter(call_data: CallModelData[Any]) -> ModelInputData:
        model_data = call_data.model_data
        text = _extract_input_text(model_data.input)
        meta = {
            "stage": "model_input_filter",
            "agent": getattr(call_data.agent, "name", ""),
        }
        try:
            verdict = await config.get_client().guard(
                {"input": text},
                direction="input",
                protocol=config.protocol,
                session_id=_resolve_value(config.session_id, call_data.context),
                consumer_id=_resolve_value(config.consumer_id, call_data.context),
                attributes=_build_attributes(config, agent=call_data.agent),
            )
        except Exception as exc:
            if config.fail_open:
                return model_data
            raise TrustGuardBlockedError(
                f"TrustGuard evaluation failed: {exc}",
                info={
                    "stage": "model_input_filter",
                    "status": "error",
                    "fail_open": False,
                    "error": str(exc),
                },
            ) from exc

        decision, info = await _evaluate_verdict_decision(
            verdict,
            config=config,
            stage="model_input_filter",
            meta=meta,
            supports_transform=True,
        )
        if decision == "block":
            raise TrustGuardBlockedError(
                config.block_message, verdict=verdict, info=info
            )
        if decision == "transform" and verdict.transformed_payload is not None:
            rewritten = _apply_transformed_input(
                model_data.input, verdict.transformed_payload
            )
            return ModelInputData(
                input=rewritten, instructions=model_data.instructions
            )
        return model_data

    return _filter
