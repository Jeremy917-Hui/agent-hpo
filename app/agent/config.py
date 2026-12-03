"""Backend-only model configuration; keep API keys out of repr and logs."""

import math
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dotenv import dotenv_values

from app.config import SOURCE_ROOT


class AgentConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class AgentSettings:
    api_key: str = field(default="", repr=False)
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen-plus"
    qwen_timeout_seconds: float = 60
    tool_timeout_seconds: float = 15
    max_rounds: int = 10
    max_tool_calls: int = 24
    max_tokens: int = 2048

    def __post_init__(self):
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in {"https", "http"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or (parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"})
        ):
            raise AgentConfigurationError("LLM_BASE_URL 需要 HTTPS URL（本机测试可用回环 HTTP）。")
        if not self.model.strip():
            raise AgentConfigurationError("请设置 LLM_MODEL。")
        if any(not math.isfinite(value) or value <= 0 for value in
               (self.qwen_timeout_seconds, self.tool_timeout_seconds)):
            raise AgentConfigurationError("Qwen 和 MCP 的超时必须是有限正数。")
        if not (1 <= self.max_rounds <= 30 and 1 <= self.max_tool_calls <= 80 and 128 <= self.max_tokens <= 8192):
            raise AgentConfigurationError("Agent 轮数、工具次数或输出 token 配置超限。")

    @classmethod
    def load(cls):
        values = {**dotenv_values(SOURCE_ROOT / ".env"), **os.environ}
        try:
            return cls(
                api_key=values.get("LLM_API_KEY") or values.get("QWEN_API_KEY") or "",
                base_url=values.get("LLM_BASE_URL") or values.get("QWEN_BASE_URL") or cls.base_url,
                model=values.get("LLM_MODEL") or values.get("QWEN_MODEL") or cls.model,
                qwen_timeout_seconds=float(values.get("QWEN_TIMEOUT_SECONDS") or 60),
                tool_timeout_seconds=float(values.get("MCP_TOOL_TIMEOUT_SECONDS") or 15),
                max_rounds=int(values.get("AGENT_MAX_ROUNDS") or 10),
                max_tool_calls=int(values.get("AGENT_MAX_TOOL_CALLS") or 24),
                max_tokens=int(values.get("QWEN_MAX_TOKENS") or 2048),
            )
        except (TypeError, ValueError) as error:
            if isinstance(error, AgentConfigurationError):
                raise
            raise AgentConfigurationError("Agent 配置中的数字格式无效。") from error

    def require_qwen(self):
        if not self.api_key.strip():
            raise AgentConfigurationError("未配置 LLM_API_KEY，请在本机后端设置模型服务密钥。")
