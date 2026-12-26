"""LLM Manager 虚拟 Provider —— 单一注册进 AstrBot 的 Provider 实例。

职责：
  - 注册为 AstrBot 的 provider 类型 `llm_manager`，由用户在 WebUI 建一个实例。
  - 收到请求时，根据当前全局默认 / 会话切换 / 请求显式模型，从 Store 路由到真实后端。
  - 动态实例化 AstrBot 内置 Provider（如 openai_chat_completion）并委托调用。
  - 按模型能力自动降级（图片/音频/工具调用不支持时忽略或降级）。

设计要点：
  - Store 单例由插件 Star 初始化时通过 set_store() 注入；
    Provider 独立被 AstrBot 实例化时走懒加载兜底。
  - 后端实例按 source id 缓存，避免每次请求都新建。
"""
from __future__ import annotations

import asyncio
import email.utils
import json
import math
import re
import sys
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from typing import Any

from astrbot.api import logger
from astrbot.api.provider import Provider
from astrbot.api.star import StarTools
from astrbot.core.provider.register import provider_cls_map

from .store import DEFAULT_MODALITIES, Store

PROVIDER_TYPE_NAME = "llm_manager"
_PLUGIN_NAME = "astrbot_plugin_llm_manager"

#: Provider 实现版本标记。AstrBot 只会重建插件模块、不会重建已缓存的
#: Provider 实例；插件加载时对比该标记即可识别“还在跑旧代码”的实例。
PROVIDER_IMPL_VERSION = 6

#: sticky 降级冷却到期后，后台探活主模型的单次超时（秒）
RECOVERY_PROBE_TIMEOUT_SECONDS = 15.0

#: 模块级 Store 单例，由插件 Star 初始化时注入
_store: Store | None = None

#: 是否把路由诊断按 INFO 输出；False 时降为 DEBUG
_verbose_routing_log = True

#: 有备选可切时委派后端的单次请求超时（秒）；None 表示沿用源配置
_fallback_timeout: int | None = None

#: 是否单独发送故障转移回执（降级/恢复）；由插件配置注入
_notify_degrade = True

#: 每个会话上次已提示的路由：umo -> (当时的主模型, 实际模型)
_notice_state: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}

#: 回执发送器，由插件主类注入（内部走 context.send_message）
_notice_sender: Any = None
_notice_sender_warned = False


def set_store(store: Store) -> None:
    """由插件主类在 __init__ 时注入共享 Store。"""
    global _store
    _store = store


def set_verbose_logging(enabled: bool) -> None:
    """由插件主类按 WebUI 配置切换路由日志级别。"""
    global _verbose_routing_log
    _verbose_routing_log = bool(enabled)


def _routing_log(message: str, *args: Any) -> None:
    """按开关输出路由诊断：开启时 INFO，关闭时 DEBUG。"""
    (logger.info if _verbose_routing_log else logger.debug)(message, *args)


def set_fallback_timeout(seconds: int | None) -> None:
    """由插件主类按 WebUI 配置设置委派超时；<=0 表示沿用源自身配置。"""
    global _fallback_timeout
    try:
        value = int(seconds or 0)
    except (TypeError, ValueError):
        value = 0
    _fallback_timeout = value if value > 0 else None


def set_degrade_notify(enabled: bool) -> None:
    """由插件主类按 WebUI 配置开关“故障转移回执”。"""
    global _notify_degrade
    _notify_degrade = bool(enabled)


def set_notice_sender(sender: Any) -> None:
    """注入回执发送器：async (umo, notice) -> None，由插件主类提供。

    notice 为回执描述 dict（title/rows/text 等），发送端可据此渲染图片。
    """
    global _notice_sender, _notice_sender_warned
    _notice_sender = sender
    _notice_sender_warned = False


def reset_notice_state() -> None:
    """清空会话提示状态（测试与热重载时调用）。"""
    _notice_state.clear()


async def _emit_notice(umo: str | None, notice: dict[str, Any]) -> None:
    """把故障转移回执作为独立消息发出；失败只记异常类型，不影响对话。"""
    global _notice_sender_warned
    if not notice or not umo:
        return
    if _notice_sender is None:
        if not _notice_sender_warned:
            _notice_sender_warned = True
            logger.info("[LLM Manager] 未注入回执发送器，故障转移回执无法单独发送")
        return
    try:
        await _notice_sender(umo, notice)
    except Exception as exc:  # noqa: BLE001
        logger.info("[LLM Manager] 故障转移回执发送失败：%s", type(exc).__name__)


def get_store() -> Store:
    """懒加载 Store（Provider 实例独立于插件 Star 被实例化时兜底）。

    每次取用前检查磁盘是否有外部写入：插件热重载后可能存在两个 Store
    实例，指令侧清除的会话切换必须让路由侧也立刻看到，否则会出现
    “指令显示已恢复、实际仍走旧模型”的假象。
    """
    global _store
    if _store is None:
        data_dir = StarTools.get_data_dir(_PLUGIN_NAME)
        _store = Store(data_dir / "backends.json")
    else:
        _store.refresh_if_changed()
    return _store


def _conversation_key(session_id: str | None, kwargs: dict[str, Any]) -> str | None:
    """从会话上下文提取统一消息源（umo），用于会话级切换。"""
    conv = kwargs.get("conversation")
    umo = getattr(conv, "umo", None)
    if umo:
        return str(umo)
    if session_id:
        return str(session_id)
    return None


def _parse_usage_obj(usage: Any) -> dict[str, int] | None:
    """从 usage 对象中解析 prompt_tokens/completion_tokens/total_tokens。

    兼容多种字段命名（OpenAI 标准 / Gemini / Anthropic 等）。
    """
    prompt = None
    completion = None
    total = None

    for attr in ("prompt_tokens", "input_tokens", "input", "prompt_token_count"):
        val = getattr(usage, attr, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(attr)
        if val is not None:
            try:
                prompt = int(val)
                break
            except (TypeError, ValueError):
                pass

    for attr in ("completion_tokens", "output_tokens", "output", "candidates_token_count"):
        val = getattr(usage, attr, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(attr)
        if val is not None:
            try:
                completion = int(val)
                break
            except (TypeError, ValueError):
                pass

    for attr in ("total_tokens", "total", "total_token_count"):
        val = getattr(usage, attr, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(attr)
        if val is not None:
            try:
                total = int(val)
                break
            except (TypeError, ValueError):
                pass

    if total is None and (prompt is not None or completion is not None):
        total = (prompt or 0) + (completion or 0)

    if prompt is None and completion is None and total is None:
        return None

    return {
        "prompt_tokens": prompt or 0,
        "completion_tokens": completion or 0,
        "total_tokens": total or 0,
    }


def _extract_usage(response: Any) -> dict[str, int] | None:
    """从 Provider 响应中提取 token 用量。

    尝试多种可能的属性路径：
      - response.usage / token_usage / usage_metadata
      - response.raw_completion.usage
      - response 本身就是 usage 对象
    """
    if isinstance(response, str):
        return None

    # 1. 直接从响应对象的 usage 类属性提取
    for attr in ("usage", "token_usage", "usage_metadata"):
        usage = getattr(response, attr, None)
        if usage is not None:
            result = _parse_usage_obj(usage)
            if result:
                return result

    # 2. 从 raw_completion 提取
    raw = getattr(response, "raw_completion", None)
    if raw is not None:
        for attr in ("usage", "usage_metadata"):
            usage = getattr(raw, attr, None)
            if usage is not None:
                result = _parse_usage_obj(usage)
                if result:
                    return result

    # 3. 响应对象本身可能就是 usage（兜底）
    result = _parse_usage_obj(response)
    if result:
        return result

    return None


# ---------- 故障转移：错误分类 ----------

_STATUS_IN_MESSAGE = re.compile(r"(?<![\d.])([45]\d{2})(?![\d.])")
_UNBLOCK_ISO_RE = re.compile(
    r"(?:earliest\s+unblock\s+at|unblock\s+at|retry\s+after|reset\s+at|"
    r"available\s+at|恢复时间[：:]?)\s*"
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)",
    re.IGNORECASE,
)
_RETRY_AFTER_DURATION_RE = re.compile(
    r"(?:retry|try\s+again|wait|unblock)\s+(?:after|in)\s+"
    r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b",
    re.IGNORECASE,
)
_ZH_UNBLOCK_DURATION_RE = re.compile(
    r"(?:(\d+)\s*小时)?\s*(?:(\d+)\s*分(?:钟)?)?\s*(?:(\d+)\s*秒)?\s*后(?:解封|恢复|重试)"
)

_CONTEXT_PATTERNS = (
    "context length", "context window", "maximum context", "too many tokens",
    "reduce the length", "上下文长度", "上下文过长",
)
_CONTENT_POLICY_PATTERNS = (
    "content policy", "content_policy", "content filter", "content_filter",
    "safety", "内容政策", "违规内容", "安全策略",
)
_MODEL_MISSING_PATTERNS = (
    "model not found", "model_not_found", "unknown model", "invalid model",
    "no such model", "does not exist", "模型不存在", "模型未找到",
)
_MODEL_UNAVAILABLE_PATTERNS = (
    "model_unavailable", "model is unavailable", "model unavailable",
    "model_blocked", "model blocked", "per-model cooldown", "model cooldown",
    "model rate limit", "try another model", "no available channel",
    "no available account", "无可用渠道", "没有可用渠道", "模型不可用",
    "模型冷却", "当前分组上游负载",
)
_AUTH_QUOTA_PATTERNS = (
    "invalid api key", "incorrect api key", "authentication", "unauthorized",
    "permission denied", "insufficient quota", "quota exceeded",
    "insufficient_quota", "insufficient balance", "billing",
    "欠费", "余额不足", "鉴权失败", "密钥无效",
)
_RATE_LIMIT_PATTERNS = (
    "rate limit", "rate_limit", "too many requests",
    "usage exceeds frequency", "exceeds frequency", "frequency limit",
    "请求过于频繁", "频率限制", "触发限流", "调用频率",
)
_BAD_REQUEST_PATTERNS = (
    "invalid request", "invalid parameter", "bad request", "unprocessable",
    "参数错误", "请求参数",
)
_SOURCE_RETRY_PATTERNS = (
    "timeout", "timed out", "time out", "connection", "connect error",
    "network", "dns", "ssl", "econnreset", "econnrefused", "enotfound",
    "连接失败", "连接超时", "网络错误",
)
_MODEL_RETRY_PATTERNS = (
    "overloaded", "service unavailable", "temporarily unavailable",
    "internal server error", "bad gateway", "gateway timeout",
    "server error", "服务不可用", "负载已饱和", "负载过高",
)


def _exception_status(exc: BaseException) -> int | None:
    """尽量从异常对象里提取 HTTP 状态码。"""
    for obj in (exc, getattr(exc, "response", None)):
        if obj is None:
            continue
        if isinstance(obj, dict):
            values = [
                obj.get("status_code"), obj.get("status"), obj.get("http_status"),
            ]
        else:
            values = [
                getattr(obj, "status_code", None),
                getattr(obj, "status", None),
                getattr(obj, "http_status", None),
            ]
        for value in values:
            if value is None or isinstance(value, bool):
                continue
            try:
                code = int(value)
            except (TypeError, ValueError):
                continue
            if 100 <= code <= 599:
                return code
    return None


def _classify_error(exc: BaseException) -> tuple[bool, str, str]:
    """判断异常是否值得换模型重试。

    Returns:
        (retryable, cooldown_scope, reason)
        cooldown_scope: "source" / "model" / ""
    """
    name = type(exc).__name__.casefold()
    text = str(exc).casefold()
    code = _exception_status(exc)

    # 用户取消、生成器关闭等不应重试
    if "cancel" in name or "generator exit" in name:
        return False, "", "cancelled"

    # 请求本身有问题，换模型也救不回来
    if any(p in text for p in _CONTEXT_PATTERNS):
        return False, "", "context_length"
    if any(p in text for p in _CONTENT_POLICY_PATTERNS):
        return False, "", "content_policy"

    # 模型下线/名字错误：换备选有意义
    if any(p in text for p in _MODEL_MISSING_PATTERNS):
        return True, "model", "model_not_found"

    # 模型级不可用/冷却/无渠道（部分中转网关会包成 HTTP 400）：只冷却当前模型
    if any(p in text for p in _MODEL_UNAVAILABLE_PATTERNS):
        return True, "model", "model_unavailable"

    # 鉴权/欠费：同 key 的其他模型没意义，但换 source 可能有用
    if any(p in text for p in _AUTH_QUOTA_PATTERNS):
        return True, "source", "auth_or_quota"

    # 限流/频控（如上游 6004 usage exceeds frequency 被网关包成 HTTP 400）
    if any(p in text for p in _RATE_LIMIT_PATTERNS):
        if code == 429:
            return True, "source", "source_429"
        return True, "model", "rate_limit"

    # 服务端过载/不可用被网关误包成 HTTP 400 时仍应降级；真 5xx 留给下方保留精确状态码
    if (code is None or not (500 <= code <= 599)) and any(
        p in text for p in _MODEL_RETRY_PATTERNS
    ):
        return True, "model", "server_error"

    if code is not None:
        if code in (400, 413, 422):
            return False, "", "bad_request"
        if code in (401, 403, 402, 408, 409, 425, 429):
            return True, "source", f"source_{code}"
        if code == 404:
            return True, "model", "model_not_found"
        if 500 <= code <= 599:
            return True, "model", f"server_{code}"

    if any(k in name for k in (
        "timeout", "connect", "network", "transport", "protocol", "dns", "ssl",
    )):
        return True, "source", "timeout_or_connection"
    if any(k in name for k in ("ratelimit", "quota")):
        return True, "source", "rate_limit"
    if "notfound" in name:
        return True, "model", "model_not_found"
    if any(k in name for k in ("authentication", "permission", "unauthorized")):
        return True, "source", "auth"
    if any(k in name for k in ("badrequest", "invalidrequest", "unprocessable")):
        return False, "", "bad_request"

    if any(p in text for p in _BAD_REQUEST_PATTERNS):
        return False, "", "bad_request"
    if any(p in text for p in _SOURCE_RETRY_PATTERNS):
        return True, "source", "timeout_or_connection"
    if any(p in text for p in _MODEL_RETRY_PATTERNS):
        return True, "model", "server_error"

    match = _STATUS_IN_MESSAGE.search(text)
    if match:
        status = int(match.group(1))
        if status in (400, 413, 422):
            return False, "", "bad_request"
        if status in (401, 403, 402, 408, 409, 425, 429):
            return True, "source", f"source_{status}"
        if status == 404:
            return True, "model", "model_not_found"
        if 500 <= status <= 599:
            return True, "model", f"server_{status}"

    return False, "", "unknown"


def _extract_retry_after_seconds(
    exc: BaseException,
    now: datetime | None = None,
) -> int | None:
    """尝试从异常的响应头或报错正文中解析上游明确给出的解封/重试等待秒数。

    支持：
      - HTTP Retry-After 响应头（数字秒数或 HTTP 日期）
      - 报错中的 ISO-8601 解封时间（如 `earliest unblock at 2026-12-25T16:28:06+08:00`）
      - 报错中的相对时长（如 `retry after 45s`、`try again in 5 minutes`、`1小时44分后解封`）
    """
    current = now if now is not None else datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    # 1. HTTP Retry-After 头
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is None and isinstance(resp, dict):
        headers = resp.get("headers")
    raw_header = None
    if headers is not None:
        if hasattr(headers, "get"):
            raw_header = headers.get("retry-after") or headers.get("Retry-After")
        if raw_header is None and hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).casefold() == "retry-after":
                    raw_header = v
                    break
    if raw_header is not None:
        header_str = str(raw_header).strip()
        if header_str:
            try:
                secs = math.ceil(float(header_str))
                if secs > 0:
                    return secs
            except ValueError:
                try:
                    dt = email.utils.parsedate_to_datetime(header_str)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = math.ceil((dt - current).total_seconds())
                    if delta > 0:
                        return delta
                except (TypeError, ValueError, OverflowError):
                    pass

    text = str(exc or "")
    if not text:
        return None

    # 2. ISO-8601 解封时间
    match = _UNBLOCK_ISO_RE.search(text)
    if match:
        iso_str = match.group(1).strip()
        if iso_str.endswith(("Z", "z")):
            iso_str = iso_str[:-1] + "+00:00"
        elif re.search(r"[+-]\d{4}$", iso_str):
            iso_str = iso_str[:-2] + ":" + iso_str[-2:]
        try:
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is None:
                local_tz = datetime.now().astimezone().tzinfo or timezone.utc
                dt = dt.replace(tzinfo=local_tz)
            delta = math.ceil((dt.astimezone(timezone.utc) - current.astimezone(timezone.utc)).total_seconds())
            if delta > 0:
                return delta
        except ValueError:
            pass

    # 3. 英文相对等待时长
    match = _RETRY_AFTER_DURATION_RE.search(text)
    if match:
        amount = float(match.group(1))
        unit = match.group(2).casefold()
        mult = 3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1
        secs = math.ceil(amount * mult)
        if secs > 0:
            return secs

    # 4. 中文相对时长（如“1小时44分后解封”）
    match = _ZH_UNBLOCK_DURATION_RE.search(text)
    if match and any(match.groups()):
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2) or 0)
        seconds = int(match.group(3) or 0)
        total = hours * 3600 + minutes * 60 + seconds
        if total > 0:
            return total

    return None


def _error_label(exc: BaseException) -> str:
    """日志用的错误标签，只包含异常类型和状态码，不泄露密钥。"""
    status = _exception_status(exc)
    label = type(exc).__name__
    return f"{label} status={status}" if status else label


def _route_key(routed: dict[str, Any]) -> tuple[str, str]:
    return routed["instance"]["id"], routed["model_name"]


def _describe_route(routed: dict[str, Any]) -> str:
    return f"{routed['instance']['id']}/{routed['model_name']}"


#: 回复提示里展示的失败原因（只含类别，不含密钥与请求内容）
_NOTICE_REASONS = {
    "timeout_or_connection": "超时或网络异常",
    "rate_limit": "触发限流",
    "auth_or_quota": "鉴权或额度异常",
    "auth": "鉴权失败",
    "model_not_found": "模型不可用",
    "model_unavailable": "模型冷却或不可用",
    "server_error": "服务端错误",
    "context_length": "上下文超长",
    "content_policy": "内容被拒绝",
    "bad_request": "请求不合法",
    "cancelled": "请求已取消",
}


def _notice_reason_text(exc: BaseException | None) -> str:
    """把失败归类为一句中文原因，用于回执；未知时保留分类名。"""
    if exc is None:
        return ""
    try:
        _, _, reason = _classify_error(exc)
    except Exception:  # noqa: BLE001
        return ""
    if reason.startswith(("source_", "server_")):
        return f"HTTP {reason.split('_', 1)[1]}"
    return _NOTICE_REASONS.get(reason, reason)


def _notice_reason(exc: BaseException | None) -> str:
    """失败原因的括号写法；无原因时返回空串。"""
    text = _notice_reason_text(exc)
    return f"（{text}）" if text else ""


def _remember_notice(
    key: str,
    default_key: tuple[str, str],
    effective_key: tuple[str, str],
) -> None:
    """记录某会话上次已提示的路由；最多保留 200 个会话。"""
    _notice_state.pop(key, None)
    _notice_state[key] = (default_key, effective_key)
    while len(_notice_state) > 200:
        _notice_state.pop(next(iter(_notice_state)), None)


def _is_route_cooling(store: Any, routed: dict[str, Any]) -> bool:
    return store.is_cooling(
        routed["instance"]["id"],
        routed["model_name"],
        (routed.get("source") or {}).get("id", ""),
    )


def _required_modalities(
    image_urls: list[str] | None,
    audio_urls: list[str] | None,
    func_tool: Any,
) -> set[str]:
    """本次请求必须由路由目标支持的能力集合。"""
    required: set[str] = set()
    if image_urls:
        required.add("image")
    if audio_urls:
        required.add("audio")
    if func_tool is not None:
        required.add("tool_use")
    return required


class LLMManagerProvider(Provider):
    """虚拟 Provider：注册为 `llm_manager` 类型，路由到真实后端。"""

    def __init__(self, provider_config: dict[str, Any], provider_settings: Any) -> None:
        Provider.__init__(self, provider_config, provider_settings)
        self._backend_cache: dict[tuple[str, str], Any] = {}
        self._probe_tasks: set[asyncio.Task[Any]] = set()
        # 记录创建时的实现版本与模块对象：插件热重载后，这两者都会与
        # 当前模块不一致，插件据此主动重建 Provider，免去完整重启。
        self._impl_version = PROVIDER_IMPL_VERSION
        self._impl_module = sys.modules.get(__name__)
        # model 字段是占位符（用户在 WebUI 填什么都行，实际模型由 Store 路由决定）
        self.set_model(str(provider_config.get("model") or PROVIDER_TYPE_NAME))

    # ---------- Provider 接口（AstrBot 要求实现）----------

    def get_current_key(self) -> str:
        return ""

    def set_key(self, key: str) -> None:
        # 虚拟 Provider 不直接持有 key，真实 key 在各 Source 中
        pass

    async def get_models(self) -> list[str]:
        """返回当前可用的模型名列表（去重，按目录顺序）。"""
        seen: list[str] = []
        for item in get_store().build_catalog():
            if item["model"] not in seen:
                seen.append(item["model"])
        return seen

    # ---------- 后端实例化与缓存 ----------

    def _backend_for(
        self,
        source: dict[str, Any],
        timeout_seconds: int | None = None,
        model_name: str | None = None,
    ) -> Any:
        """根据 Source 配置实例化 AstrBot 内置 Provider。

        缓存键包含完整后端配置指纹与模型名：用户修改 Key、api_base、
        超时、代理或自定义头后会自动重建；同一源下不同模型各自持有
        实例，避免并发请求互相改写 model 字段。
        """
        cfg = get_store().source_config(source)
        if timeout_seconds and timeout_seconds > 0:
            cfg["timeout"] = int(timeout_seconds)
        fingerprint = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
        source_id = str(cfg.get("id", ""))
        model_key = str(model_name or "")
        key = (source_id, fingerprint, model_key)
        cached = self._backend_cache.get(key)
        if cached is not None:
            return cached

        type_name = source.get("type", "openai_chat_completion")
        meta = provider_cls_map.get(type_name)
        if meta is None or meta.cls_type is None:
            raise RuntimeError(
                f"未知的提供商类型 {type_name!r}（站名：{source.get('site', '')}）。"
            )

        cls = meta.cls_type
        try:
            backend = cls(cfg, self.provider_settings)
        except TypeError:
            # 某些 Provider 构造函数只接受一个参数
            backend = cls(cfg)

        # 清掉同一源、旧配置指纹的缓存，避免 Key 轮换后缓存无限增长；
        # 同源同指纹下的其他模型实例保留，互不干扰。
        for cached_key in list(self._backend_cache):
            if (
                isinstance(cached_key, tuple)
                and cached_key[0] == source_id
                and len(cached_key) >= 2
                and cached_key[1] != fingerprint
            ):
                self._backend_cache.pop(cached_key, None)
        self._backend_cache[key] = backend
        return backend

    def _record_usage(
        self,
        routed: dict[str, Any],
        usage: dict[str, int] | None,
        primary: dict[str, Any] | None = None,
    ) -> None:
        """记录一次成功调用的 token 消耗；失败尝试不记录，避免重复计数。"""
        if not usage:
            return
        fallback_from = ""
        if primary is not None and _route_key(primary) != _route_key(routed):
            fallback_from = _describe_route(primary)
        try:
            get_store().stats.record(
                model=routed["model_name"],
                instance_id=routed["instance"]["id"],
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                fallback_from=fallback_from,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[LLM Manager] 记录 token 消耗失败: %s", e)

    # ---------- 能力降级 ----------

    def _filter_by_modalities(
        self,
        model_entry: dict[str, Any],
        image_urls: list[str] | None,
        audio_urls: list[str] | None,
        func_tool: Any,
    ) -> tuple[list[str] | None, list[str] | None, Any]:
        """根据模型能力声明，自动降级不支持的输入类型。"""
        mods = set(model_entry.get("modalities") or DEFAULT_MODALITIES)
        model_name = model_entry.get("name", "?")

        if image_urls and "image" not in mods:
            logger.warning("模型 %s 不支持图片输入，已自动忽略本轮图片。", model_name)
            image_urls = None
        if audio_urls and "audio" not in mods:
            logger.warning("模型 %s 不支持音频输入，已自动忽略本轮音频。", model_name)
            audio_urls = None
        if func_tool is not None and "tool_use" not in mods:
            logger.warning("模型 %s 不支持工具调用，已自动降级为纯文本对话。", model_name)
            func_tool = None

        return image_urls, audio_urls, func_tool

    # ---------- 模型应用（强制覆盖后端 model 字段）----------

    def _apply_model_to_backend(self, backend: Any, model_name: str) -> None:
        """把路由到的模型名强制应用到后端实例，防止后端用配置里的旧模型。

        多管齐下：set_model() + provider_config["model"] + 实例属性。
        """
        try:
            backend.set_model(model_name)
        except Exception:
            pass
        try:
            cfg = getattr(backend, "provider_config", None)
            if isinstance(cfg, dict):
                cfg["model"] = model_name
        except Exception:
            pass
        for attr in ("model", "_model", "model_name"):
            try:
                if hasattr(backend, attr):
                    setattr(backend, attr, model_name)
            except Exception:
                pass

        # 诊断日志：确认模型已应用；属于逐请求细节，固定 DEBUG，
        # 避免 verbose_routing_log 开启时每请求两行 INFO。
        logger.debug(
            "[LLM Manager] 后端模型已设置 | type=%s model_attr=%r config_model=%r",
            type(backend).__name__,
            getattr(backend, "model", "?"),
            getattr(getattr(backend, "provider_config", {}), "get", lambda k: "?")("model")
            if isinstance(getattr(backend, "provider_config", None), dict) else "?",
        )

    # ---------- 路由 ----------

    def _apply_degraded(
        self,
        store: Any,
        routed: dict[str, Any],
        explicit_model: bool,
        required_modalities: set[str] | None = None,
    ) -> dict[str, Any]:
        """sticky 模式的全局降级：主模型冷却期间所有会话共用降级模型。

        只在“按全局默认路由”的请求上生效；手动 /llmm use -c 与请求显式
        指定的模型优先。主模型冷却结束后自动清除降级状态，下一轮重新从
        主模型开始探测。

        降级目标不满足本次请求的能力要求（图片/音频/工具）时不做全局
        降级，交给按能力过滤过的正常候选链，避免图片被静默丢弃。
        """
        fb = store.fallback_config()
        if not fb.get("enabled") or fb.get("mode") != "sticky":
            if store.degraded_model() is not None:
                store.clear_degraded()
            return routed
        if explicit_model:
            return routed

        degraded = store.degraded_model()
        if not degraded:
            return routed
        default = store.resolve(umo=None)
        if default is None:
            store.clear_degraded()
            return routed
        # 手动切换或显式模型：不应用全局降级
        if _route_key(routed) != _route_key(default):
            return routed

        source_id = (default.get("source") or {}).get("id", "")
        target = store.route_entry(degraded["instance_id"], degraded["model"])
        if target is None:
            store.clear_degraded()
            return routed
        required = set(required_modalities or ())
        if required and not required.issubset(
            set(target["model_entry"].get("modalities") or [])
        ):
            # 保留降级状态给后续纯文本请求使用，本次请求走正常候选链
            return routed
        if _is_route_cooling(store, target):
            # 降级目标自身已失败并冷却：本轮按池顺序改用下一个未冷却的备选，
            # 避免每次请求都先等它超时一次。
            replacement = next(
                (
                    entry
                    for entry in store.resolve_fallback_entries(required)
                    if _route_key(entry) != _route_key(default)
                    and not _is_route_cooling(store, entry)
                ),
                None,
            )
            if replacement is not None:
                store.set_degraded(
                    replacement["instance"]["id"], replacement["model_name"]
                )
                target = replacement

        if not store.is_cooling(
            default["instance"]["id"], default["model_name"], source_id
        ):
            base_cooldown = int(fb.get("cooldown_seconds") or 0)
            # 冷却开启且存在健康备选时：后台静默探活主模型，本条聊天继续走备选，
            # 避免主模型尚未恢复时让真实聊天请求干等超时或引发并发惊群。
            if (
                base_cooldown > 0
                and not _is_route_cooling(store, target)
                and self._schedule_primary_probe(store, default, base_cooldown)
            ):
                return target
            store.clear_degraded()
            return routed

        return target

    def _schedule_primary_probe(
        self,
        store: Any,
        default: dict[str, Any],
        base_cooldown: int,
    ) -> bool:
        """单并发调度主模型后台探活；无可用事件循环时返回 False 回退直探。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        inst_id = default["instance"]["id"]
        model_name = default["model_name"]
        try_begin = getattr(store, "try_begin_probe", None)
        if callable(try_begin) and not try_begin(inst_id, model_name):
            # 已有后台探活在途：本条请求直接继续走备用，不重复发起探活
            return True
        try:
            task = loop.create_task(
                self._probe_primary(store, default, base_cooldown)
            )
        except Exception:  # noqa: BLE001
            end_probe = getattr(store, "end_probe", None)
            if callable(end_probe):
                end_probe(inst_id, model_name)
            return False
        self._probe_tasks.add(task)
        task.add_done_callback(self._probe_tasks.discard)
        return True

    async def _probe_primary(
        self,
        store: Any,
        default: dict[str, Any],
        base_cooldown: int,
    ) -> None:
        """后台轻量探测主模型是否已恢复，成功才解除全局降级，失败则指数退避。"""
        inst_id = default["instance"]["id"]
        model_name = default["model_name"]
        source_id = (default.get("source") or {}).get("id", "")
        default_key = _route_key(default)
        try:
            current_default = store.resolve(umo=None)
            if (
                current_default is None
                or _route_key(current_default) != default_key
                or store.degraded_model() is None
            ):
                return

            backend = self._backend_for(
                default["source"], _fallback_timeout, model_name
            )
            self._apply_model_to_backend(backend, model_name)
            test_fn = getattr(backend, "test", None)
            if not callable(test_fn):
                store.clear_degraded()
                return

            try:
                await asyncio.wait_for(
                    test_fn(), timeout=RECOVERY_PROBE_TIMEOUT_SECONDS
                )
            except asyncio.CancelledError:
                raise
            except NotImplementedError:
                store.clear_degraded()
                return
            except Exception as exc:  # noqa: BLE001
                latest_default = store.resolve(umo=None)
                if latest_default is None or _route_key(latest_default) != default_key:
                    return
                _, scope, reason = _classify_error(exc)
                hint = _extract_retry_after_seconds(exc)
                mark_fn = getattr(store, "mark_failure_cooldown", None)
                if callable(mark_fn):
                    effective_cd, streak = mark_fn(
                        inst_id,
                        model_name,
                        source_id,
                        base_cooldown,
                        scope or "model",
                        hint_seconds=hint,
                    )
                else:
                    store.mark_cooldown(
                        inst_id, model_name, source_id, base_cooldown, scope or "model"
                    )
                    effective_cd, streak = base_cooldown, 1
                logger.info(
                    "[LLM Manager] 主模型后台探活仍失败，继续保持降级 | %s | %s | 原因=%s | 下次探活=%ss(第%s次)",
                    _describe_route(default),
                    _error_label(exc),
                    reason,
                    effective_cd,
                    streak,
                )
                return

            latest_default = store.resolve(umo=None)
            if latest_default is None or _route_key(latest_default) != default_key:
                return
            store.clear_cooldown(inst_id, model_name, source_id)
            store.clear_degraded()
            logger.info(
                "[LLM Manager] 主模型后台探活成功，已恢复主模型 | %s",
                _describe_route(default),
            )
        finally:
            end_probe = getattr(store, "end_probe", None)
            if callable(end_probe):
                end_probe(inst_id, model_name)

    def _update_global_degrade(
        self,
        store: Any,
        primary: dict[str, Any],
        routed: dict[str, Any],
        used_fallback: bool,
    ) -> None:
        """成功后维护全局降级状态。

        只有从“全局默认”或“当前降级模型”出发的请求才会更新它；手动
        /llmm use -c 的会话降级不污染其他会话。
        """
        fb = store.fallback_config()
        if not fb.get("enabled") or fb.get("mode") != "sticky":
            store.clear_degraded()
            return
        default = store.resolve(umo=None)
        if default is None:
            return
        degraded = store.degraded_model()
        primary_key = _route_key(primary)
        default_key = _route_key(default)
        degraded_key = (
            (degraded["instance_id"], degraded["model"]) if degraded else None
        )
        if primary_key not in (default_key, degraded_key):
            return
        if used_fallback:
            store.set_degraded(routed["instance"]["id"], routed["model_name"])
        elif primary_key == default_key:
            store.clear_degraded()

    def _route(
        self,
        model: str | None,
        session_id: str | None,
        kwargs: dict[str, Any],
        required_modalities: set[str] | None = None,
    ) -> dict[str, Any]:
        """核心路由：根据 请求模型 / 会话切换 / 全局默认 解析到真实后端。

        返回 {source, instance, model_name, model_entry}。
        未配置任何模型时抛 RuntimeError（AstrBot 会捕获并提示用户）。
        """
        # 判断请求里的 model 是否是 LLM Manager 实例配置里的占位符
        # 如果是，说明 AstrBot 把配置里的 model 传进来了，应该忽略它（用 Store 路由）
        configured_model = str(self.provider_config.get("model") or "")
        incoming_model = model
        model_ignored = False
        if model and configured_model and model == configured_model:
            model = None
            model_ignored = True

        umo = _conversation_key(session_id, kwargs)
        store = get_store()
        routed = store.resolve(req_model=model, umo=umo)
        if routed is not None:
            routed = self._apply_degraded(
                store, routed, model is not None, required_modalities
            )

        # 诊断日志
        default_inst = store.data.get("default_instance", "")
        default_model = store.data.get("default_model", "")
        override = store.get_conversation_override(umo) if umo else None
        override_text = (
            f"{override['instance_id']}/{override['model']}" if override else "(无)"
        )
        degraded = store.degraded_model()
        degraded_text = (
            f"{degraded['instance_id']}/{degraded['model']}" if degraded else "(无)"
        )
        _routing_log(
            "[LLM Manager] 路由诊断 | incoming_model=%r placeholder=%r ignored=%s "
            "umo=%r | store default=%s/%s override=%s degraded=%s | "
            "routed: instance=%s model=%s",
            incoming_model, configured_model, model_ignored, umo,
            default_inst, default_model, override_text, degraded_text,
            routed["instance"]["id"] if routed else "None",
            routed["model_name"] if routed else "None",
        )

        if routed is None:
            raise RuntimeError(
                "LLM Manager 尚未配置任何可用模型。"
                "请先执行 /llmm add 添加后端、/llmm group add 建立分组，再用 /llmm list 查看。"
            )
        return routed

    # ---------- 故障转移 ----------

    def _build_candidates(
        self,
        primary: dict[str, Any],
        image_urls: list[str] | None,
        audio_urls: list[str] | None,
        func_tool: Any,
    ) -> list[dict[str, Any]]:
        """主模型 + 备选池，按顺序去重；备选需满足本次请求的能力要求。"""
        store = get_store()
        fb = store.fallback_config()
        if not fb.get("enabled"):
            return [primary]

        required = _required_modalities(image_urls, audio_urls, func_tool)

        candidates = [primary]
        seen = {_route_key(primary)}
        for routed in store.resolve_fallback_entries(required):
            key = _route_key(routed)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(routed)
        return candidates

    def _prepare_plan(
        self,
        primary: dict[str, Any],
        image_urls: list[str] | None,
        audio_urls: list[str] | None,
        func_tool: Any,
    ) -> dict[str, Any]:
        """构造本次请求的候选链与冷却策略。"""
        store = get_store()
        fb = store.fallback_config()
        enabled = bool(fb.get("enabled"))
        candidates = self._build_candidates(
            primary, image_urls, audio_urls, func_tool
        )
        max_attempts = (
            max(1, int(fb.get("max_attempts") or 3)) if enabled else 1
        )
        skip_cooling = enabled

        cooling = [
            store.is_cooling(
                routed["instance"]["id"],
                routed["model_name"],
                (routed.get("source") or {}).get("id", ""),
            )
            for routed in candidates
        ]
        if enabled and candidates and all(cooling):
            if len(candidates) > 1:
                logger.warning(
                    "[LLM Manager] 所有候选均在冷却，按原顺序尝试一次：%s",
                    " -> ".join(_describe_route(c) for c in candidates),
                )
            max_attempts = 1
            skip_cooling = False

        return {
            "enabled": enabled,
            "candidates": candidates,
            "max_attempts": max_attempts,
            "skip_cooling": skip_cooling,
            "cooldown_seconds": int(fb.get("cooldown_seconds") or 0),
        }

    def _log_candidate_chain(self, plan: dict[str, Any]) -> None:
        """故障转移发生时输出完整候选顺序，解释“为什么先轮到了它”。"""
        store = get_store()
        parts: list[str] = []
        for position, routed in enumerate(plan["candidates"]):
            label = _describe_route(routed)
            if position == 0:
                label += "(主)"
            elif plan["skip_cooling"]:
                remaining = store.cooldown_remaining(
                    routed["instance"]["id"],
                    routed["model_name"],
                    (routed.get("source") or {}).get("id", ""),
                )
                if remaining:
                    label += f"(冷却 {remaining}s，跳过)"
            parts.append(label)
        _routing_log("[LLM Manager] 候选顺序 | %s", " -> ".join(parts))

    def _handle_failure(
        self,
        exc: BaseException,
        routed: dict[str, Any],
        cooldown_seconds: int,
        enabled: bool,
    ) -> bool:
        """记录失败并按需标记指数退避冷却（遵循上游解封时间），返回是否可重试。"""
        retryable, scope, reason = _classify_error(exc)
        applied_cd = 0
        streak = 0
        if enabled and retryable and cooldown_seconds > 0:
            source_id = (routed.get("source") or {}).get("id", "")
            hint = _extract_retry_after_seconds(exc)
            store = get_store()
            mark_fn = getattr(store, "mark_failure_cooldown", None)
            if callable(mark_fn):
                applied_cd, streak = mark_fn(
                    routed["instance"]["id"],
                    routed["model_name"],
                    source_id,
                    cooldown_seconds,
                    scope,
                    hint_seconds=hint,
                )
            else:
                store.mark_cooldown(
                    routed["instance"]["id"],
                    routed["model_name"],
                    source_id,
                    cooldown_seconds,
                    scope,
                )
                applied_cd, streak = cooldown_seconds, 1
        log = logger.info if enabled else logger.debug
        if applied_cd > 0:
            log(
                "[LLM Manager] 模型调用失败 | %s | %s | 原因=%s | 可重试=%s | 冷却=%ss(第%s次)",
                _describe_route(routed), _error_label(exc), reason, retryable,
                applied_cd, streak,
            )
        else:
            log(
                "[LLM Manager] 模型调用失败 | %s | %s | 原因=%s | 可重试=%s",
                _describe_route(routed), _error_label(exc), reason, retryable,
            )
        return retryable

    def _on_success(
        self,
        primary: dict[str, Any],
        routed: dict[str, Any],
        usage: dict[str, int] | None,
    ) -> None:
        """成功收尾：清冷却、维护全局降级、记录 token。"""
        store = get_store()
        source_id = (routed.get("source") or {}).get("id", "")
        store.clear_cooldown(
            routed["instance"]["id"], routed["model_name"], source_id
        )

        used_fallback = _route_key(primary) != _route_key(routed)
        if used_fallback:
            logger.info(
                "[LLM Manager] 故障转移成功 | %s -> %s",
                _describe_route(primary), _describe_route(routed),
            )
        self._update_global_degrade(store, primary, routed, used_fallback)

        self._record_usage(routed, usage, primary)

    def _notice_degrade_payload(
        self,
        primary: dict[str, Any],
        routed: dict[str, Any],
        failures: list[tuple[dict[str, Any], BaseException]],
    ) -> dict[str, Any]:
        """降级回执：只强调最终选定的模型，中间跳过的候选收进一行。"""
        first_exc = failures[0][1] if failures else None
        default = get_store().resolve(umo=None)
        default_key = _route_key(default) if default is not None else None
        primary_is_default = default_key is not None and _route_key(primary) == default_key
        rows: list[dict[str, Any]] = [
            {
                "label": "当前使用",
                "value": _describe_route(routed),
                "note": "已自动切换",
                "tone": "ok",
            },
            {
                "label": "主模型" if primary_is_default else "降级目标",
                "value": _describe_route(primary),
                "note": _notice_reason_text(first_exc) or "不可用",
                "tone": "warn",
            },
        ]
        skipped: list[str] = []
        for failed, exc in failures[1:]:
            if _route_key(failed) == _route_key(primary):
                continue
            reason = _notice_reason_text(exc) or "不可用"
            skipped.append(f"{_describe_route(failed)}（{reason}）")
        if skipped:
            rows.append(
                {
                    "label": "已跳过",
                    "value": "、".join(skipped),
                    "note": f"{len(skipped)} 个",
                    "tone": "muted",
                }
            )
        if primary_is_default:
            text = (
                f"主模型 {_describe_route(primary)} 请求失败"
                f"{_notice_reason(first_exc)}，已自动降级为 {_describe_route(routed)}"
            )
        else:
            text = (
                f"备选 {_describe_route(primary)} 不可用"
                f"{_notice_reason(first_exc)}，已自动降级为 {_describe_route(routed)}"
            )
        return {
            "kind": "degrade",
            "title": "已自动降级",
            "subtitle": "主模型不可用，本次请求已由备用模型处理",
            "accent": "#F08C2E",
            "accent2": "#F7B267",
            "rows": rows,
            "text": text,
        }

    def _notice_recover_payload(self, default: dict[str, Any]) -> dict[str, Any]:
        return {
            "kind": "recover",
            "title": "主模型已恢复",
            "subtitle": "故障转移结束，后续请求回到主模型",
            "accent": "#2F9E5F",
            "accent2": "#6FCF97",
            "rows": [
                {
                    "label": "主模型",
                    "value": _describe_route(default),
                    "note": "已恢复",
                    "tone": "ok",
                }
            ],
            "text": (
                f"主模型 {_describe_route(default)} 已恢复，已自动切回主模型"
            ),
        }

    async def _notify_route(
        self,
        session_key: str | None,
        primary: dict[str, Any],
        routed: dict[str, Any],
        failures: list[tuple[dict[str, Any], BaseException]],
    ) -> None:
        """成功选定模型后最多发一条回执。

        只在“本轮真的发生了切换”时发降级回执，且只提示最终选定的模型：
        中间候选链不再逐个通知。按会话记住上次已提示的路由，sticky 后续
        直连降级目标、transient 每轮重探主模型都不会重复刷屏；回到主模型
        且请求成功时发一条恢复回执。
        """
        if not _notify_degrade or not session_key:
            return
        store = get_store()
        if not store.fallback_config().get("enabled"):
            return
        default = store.resolve(umo=None)
        if default is None:
            return
        default_key = _route_key(default)
        effective = _route_key(routed)
        previous = _notice_state.get(session_key)
        _remember_notice(session_key, default_key, effective)

        if effective == default_key:
            if (
                previous is not None
                and previous[0] == default_key
                and previous[1] != default_key
            ):
                await _emit_notice(session_key, self._notice_recover_payload(default))
            return
        # 没有任何失败记录（例如 sticky 下直接使用降级目标）不重复提示
        if not failures or previous == (default_key, effective):
            return
        await _emit_notice(
            session_key, self._notice_degrade_payload(primary, routed, failures)
        )

    # ---------- 文本对话（非流式）----------

    async def text_chat(
        self,
        prompt: str | None = None,
        session_id: str | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        func_tool: Any = None,
        contexts: list[Any] | None = None,
        system_prompt: str | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        extra_user_content_parts: Any = None,
        tool_choice: str = "auto",
        request_max_retries: int | None = None,
        **kwargs: Any,
    ) -> str:
        required = _required_modalities(image_urls, audio_urls, func_tool)
        store = get_store()
        umo = _conversation_key(session_id, kwargs)
        configured_model = str(self.provider_config.get("model") or "")
        explicit_model = bool(model) and model != configured_model
        override = store.get_conversation_override(umo) if umo else None
        # 手动会话切换与显式模型请求不参与“全局降级”提示；
        # 没有会话来源的调用（标题生成、图片描述等）也不提示，避免污染其输出。
        track_notice = bool(umo) and not explicit_model and override is None
        primary = self._route(model, session_id, kwargs, required)
        plan = self._prepare_plan(primary, image_urls, audio_urls, func_tool)
        # 有备选可切时，不让 AstrBot 核心的多次重试拖住降级：
        # 单次尝试失败即交给本插件的故障转移，超时也可由插件配置指定。
        fast_switch = len(plan["candidates"]) > 1
        delegated_retries = 1 if fast_switch else request_max_retries
        delegated_timeout = _fallback_timeout if fast_switch else None

        base_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "session_id": session_id,
            "contexts": contexts,
            "system_prompt": system_prompt,
            "tool_calls_result": tool_calls_result,
            "extra_user_content_parts": extra_user_content_parts,
            "tool_choice": tool_choice,
            "request_max_retries": delegated_retries,
            **kwargs,
        }

        attempted = 0
        last_exc: BaseException | None = None
        failures: list[tuple[dict[str, Any], BaseException]] = []

        for index, routed in enumerate(plan["candidates"]):
            if attempted >= plan["max_attempts"]:
                break
            source_id = (routed.get("source") or {}).get("id", "")
            # 候选链首位始终探测一次：主模型恢复后能立刻回到主模型，
            # 不会因为残留冷却被长期跳过。冷却只用于跳过后续备选。
            if (
                index > 0
                and plan["skip_cooling"]
                and store.is_cooling(
                    routed["instance"]["id"], routed["model_name"], source_id
                )
            ):
                remaining = store.cooldown_remaining(
                    routed["instance"]["id"], routed["model_name"], source_id
                )
                _routing_log(
                    "[LLM Manager] 跳过冷却中的候选：%s（剩余 %ss）",
                    _describe_route(routed),
                    remaining,
                )
                continue

            attempted += 1
            try:
                backend = self._backend_for(
                    routed["source"], delegated_timeout, routed["model_name"]
                )
                self._apply_model_to_backend(backend, routed["model_name"])
                cur_images, cur_audio, cur_tools = self._filter_by_modalities(
                    routed["model_entry"], image_urls, audio_urls, func_tool
                )
                response = await backend.text_chat(
                    image_urls=cur_images,
                    audio_urls=cur_audio,
                    func_tool=cur_tools,
                    model=routed["model_name"],
                    **base_kwargs,
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                retryable = self._handle_failure(
                    e, routed, plan["cooldown_seconds"], plan["enabled"]
                )
                if not retryable or attempted >= plan["max_attempts"]:
                    raise
                if last_exc is None:
                    self._log_candidate_chain(plan)
                last_exc = e
                failures.append((routed, e))
                continue

            try:
                usage = _extract_usage(response)
            except Exception:  # noqa: BLE001
                usage = None
            self._on_success(primary, routed, usage)
            if track_notice:
                await self._notify_route(umo, primary, routed, failures)
            return response

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLM Manager 的候选模型均处于冷却，请稍后重试。")

    # ---------- 文本对话（流式）----------

    async def text_chat_stream(
        self,
        prompt: str | None = None,
        session_id: str | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        func_tool: Any = None,
        contexts: list[Any] | None = None,
        system_prompt: str | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        tool_choice: str = "auto",
        request_max_retries: int | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        required = _required_modalities(image_urls, audio_urls, func_tool)
        store = get_store()
        umo = _conversation_key(session_id, kwargs)
        configured_model = str(self.provider_config.get("model") or "")
        explicit_model = bool(model) and model != configured_model
        override = store.get_conversation_override(umo) if umo else None
        track_notice = bool(umo) and not explicit_model and override is None
        primary = self._route(model, session_id, kwargs, required)
        plan = self._prepare_plan(primary, image_urls, audio_urls, func_tool)
        # 与 text_chat 一致：有备选时单次尝试即降级，超时按插件配置
        fast_switch = len(plan["candidates"]) > 1
        delegated_retries = 1 if fast_switch else request_max_retries
        delegated_timeout = _fallback_timeout if fast_switch else None

        base_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "session_id": session_id,
            "contexts": contexts,
            "system_prompt": system_prompt,
            "tool_calls_result": tool_calls_result,
            "tool_choice": tool_choice,
            "request_max_retries": delegated_retries,
            **kwargs,
        }

        attempted = 0
        last_exc: BaseException | None = None
        failures: list[tuple[dict[str, Any], BaseException]] = []

        for index, routed in enumerate(plan["candidates"]):
            if attempted >= plan["max_attempts"]:
                break
            source_id = (routed.get("source") or {}).get("id", "")
            # 首位候选始终探测一次，避免主模型恢复后仍被冷却长期跳过。
            if (
                index > 0
                and plan["skip_cooling"]
                and store.is_cooling(
                    routed["instance"]["id"], routed["model_name"], source_id
                )
            ):
                remaining = store.cooldown_remaining(
                    routed["instance"]["id"], routed["model_name"], source_id
                )
                _routing_log(
                    "[LLM Manager] 跳过冷却中的候选：%s（剩余 %ss）",
                    _describe_route(routed),
                    remaining,
                )
                continue

            attempted += 1
            usage: dict[str, int] | None = None
            visible = False
            notice_sent = False
            try:
                backend = self._backend_for(
                    routed["source"], delegated_timeout, routed["model_name"]
                )
                self._apply_model_to_backend(backend, routed["model_name"])
                cur_images, cur_audio, cur_tools = self._filter_by_modalities(
                    routed["model_entry"], image_urls, audio_urls, func_tool
                )
                async for chunk in backend.text_chat_stream(
                    image_urls=cur_images,
                    audio_urls=cur_audio,
                    func_tool=cur_tools,
                    model=routed["model_name"],
                    **base_kwargs,
                ):
                    # 空 chunk 不转发，也不算“已经输出”，仍允许故障转移
                    if isinstance(chunk, str):
                        if not chunk:
                            continue
                    else:
                        # 非字符串 chunk（工具调用/用量）一旦出现就不再切换
                        try:
                            candidate = _extract_usage(chunk)
                        except Exception:  # noqa: BLE001
                            candidate = None
                        if candidate:
                            usage = candidate
                    if not visible:
                        # 首个可见内容出现即确定最终模型：先发回执，再输出正文
                        visible = True
                        if track_notice and not notice_sent:
                            await self._notify_route(umo, primary, routed, failures)
                            notice_sent = True
                    yield chunk
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                retryable = self._handle_failure(
                    e, routed, plan["cooldown_seconds"], plan["enabled"]
                )
                # 已经向用户输出过内容后不再切换，避免两段拼接；其余情况交给调用方
                if visible or not retryable or attempted >= plan["max_attempts"]:
                    raise
                if last_exc is None:
                    self._log_candidate_chain(plan)
                last_exc = e
                failures.append((routed, e))
                continue
            else:
                self._on_success(primary, routed, usage)
                # 空响应也能成功返回：此时首个 chunk 还没到，补发一次回执
                if track_notice and not notice_sent:
                    await self._notify_route(umo, primary, routed, failures)
                return

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLM Manager 的候选模型均处于冷却，请稍后重试。")
