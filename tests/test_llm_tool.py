"""独立验证自然语言 LLM 工具（llm_manager）：权限、白名单/黑名单、卡片发送与指令转发。"""
from __future__ import annotations

import ast
import asyncio
import os
import re
import sys
import tempfile
import types
import unittest
import urllib.parse
from pathlib import Path
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _astrbot_stub  # noqa: E402,F401

from astrbot_plugin_llm_manager.store import DEFAULT_MODALITIES, Store  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1] / "main.py"

MODULE_CONSTANTS = {
    "_TOOL_BLOCKED_COMMANDS",
    "_TOOL_MAX_TEXT_CHARS",
    "_TOOL_MAX_LIST_INLINE",
    "_TOOL_MAX_SEARCH_LINES",
    "_TOOL_MAX_SILENT_LINES",
    "_PUBLIC_TEST_COOLDOWN_SECONDS",
    "_SENSITIVE_HEADER_KEYWORDS",
    "_ERR_URL_RE",
    "_ERR_QUERY_SECRET_RE",
    "_ERR_BEARER_RE",
    "_ERR_KEY_PREFIX_RE",
    "_ERR_KV_SECRET_RE",
    "_ERR_STATUS_RE",
}
MODULE_HELPERS = {
    "_command_argv", "_alias_argv", "_fallback_usage", "_short_help",
    "_setup_help", "_full_help", "_parse_pool_indexes", "_render_fallback",
    "_modality_mark", "_resolve_and_apply", "_render_tree",
    "_parse_tool_command", "_truncate_tool_text", "_coerce_bool",
    "_sanitize_error_text", "_public_test_error_summary",
}
MODULE_CLASSES = {"_ToolEventProxy"}
PLUGIN_METHODS = {
    "_is_bot_admin", "_is_allowed", "_deny_if_not_admin",
    "llm_use", "llm_default", "llm_fallback", "llm_stats", "llm_test", "llm_help",
    "_send_tool_image", "_tool_run_list", "_tool_run_search",
    "_run_tool_text_command", "_tool_format_current_model",
    "_tool_test_current_model", "llm_manager_tool",
}


class FakeMessageChain:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def file_image(self, path: str) -> "FakeMessageChain":
        self.items.append(("image", path))
        return self

    def message(self, text: str) -> "FakeMessageChain":
        self.items.append(("text", text))
        return self


def install_chain_stub() -> None:
    message = sys.modules.get("astrbot.core.message")
    if message is None:
        core = sys.modules["astrbot.core"]
        message = types.ModuleType("astrbot.core.message")
        core.message = message
        sys.modules["astrbot.core.message"] = message
    if not hasattr(message, "__path__"):
        message.__path__ = []  # type: ignore[attr-defined]
    event_result = types.ModuleType("astrbot.core.message.message_event_result")
    event_result.MessageChain = FakeMessageChain
    sys.modules["astrbot.core.message.message_event_result"] = event_result
    message.message_event_result = event_result


def load_tool_env(store, render_fn, logs):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in MODULE_CONSTANTS for name in targets):
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in MODULE_HELPERS:
            body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in MODULE_CLASSES:
            body.append(node)

    plugin_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LLMManagerPlugin"
    )
    tool_decorator_ok = False
    for node in plugin_cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in PLUGIN_METHODS:
            if node.name == "llm_manager_tool":
                for dec in node.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr == "llm_tool"
                    ):
                        tool_decorator_ok = True
            node.decorator_list = []
            body.append(node)

    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "AstrMessageEvent": object,
        "DEFAULT_MODALITIES": DEFAULT_MODALITIES,
        "Store": Store,
        "asyncio": asyncio,
        "inspect": __import__("inspect"),
        "os": os,
        "re": re,
        "time": __import__("time"),
        "urllib": urllib,
        "get_store": lambda: store,
        "render_catalog_image": render_fn,
        "logger": SimpleNamespace(
            info=lambda msg, *args: logs.append(("info", msg % args if args else msg)),
            warning=lambda msg, *args: logs.append(("warning", msg % args if args else msg)),
            debug=lambda msg, *args: logs.append(("debug", msg % args if args else msg)),
            error=lambda msg, *args: logs.append(("error", msg % args if args else msg)),
        ),
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace, tool_decorator_ok


class LLMToolTest(unittest.TestCase):
    def setUp(self) -> None:
        install_chain_stub()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "backends.json")
        self.store.add_source("A", "https://a.example/v1", "sk-secret-a", stype="fake")
        self.store.add_instance("A", "通用", ["m1", "m2"])
        self.store.add_source("魔搭", "https://api-inference.modelscope.cn/v1", "sk-secret-b", stype="fake")
        self.store.add_instance("魔搭", "默认", ["deepseek-ai/DeepSeek-V4.1"])
        self.store.set_default("1")

        self.logs: list[tuple[str, str]] = []
        self.rendered_paths: list[Path] = []
        self.sent_via_event: list[FakeMessageChain] = []
        self.sent_via_ctx: list[tuple[str, FakeMessageChain]] = []

        def fake_render(store, umo=None, *, catalog=None):
            fd, path = tempfile.mkstemp(suffix=".png", prefix="tool_test_")
            os.close(fd)
            p = Path(path)
            p.write_bytes(b"png")
            self.rendered_paths.append(p)
            return path

        self.render_fn = fake_render
        self.ns, self.decorator_ok = load_tool_env(self.store, self.render_fn, self.logs)

        async def ctx_send(session, chain):
            self.sent_via_ctx.append((session, chain))
            return True

        class Plugin:
            pass

        self.plugin = Plugin()
        self.plugin.config = {"admin_only": True, "enable_llm_tool": True}
        self.plugin.context = SimpleNamespace(
            send_message=ctx_send,
            astrbot_config={"admins_id": ["admin-1"]},
        )
        for name in PLUGIN_METHODS:
            setattr(self.plugin, name, MethodType(self.ns[name], self.plugin))

        async def fake_test_one(store, item):
            return (item, True, 42.0, None)

        self.plugin._test_one_model = fake_test_one

    def make_event(
        self,
        *,
        is_admin: bool = True,
        sender_id: str = "admin-1",
        message_str: str = "帮我操作一下",
        with_send: bool = True,
        send_error: Exception | None = None,
    ):
        async def send(chain):
            if send_error is not None:
                raise send_error
            self.sent_via_event.append(chain)

        ev = SimpleNamespace(
            unified_msg_origin="group-1",
            message_str=message_str,
            is_admin=lambda: is_admin,
            get_sender_id=lambda: sender_id,
            plain_result=lambda text: text,
        )
        if with_send:
            ev.send = send
        return ev

    def run_tool(self, command: str, event=None, send_image=False, **extra) -> str:
        ev = event if event is not None else self.make_event()
        return asyncio.run(
            self.plugin.llm_manager_tool(ev, command, send_image=send_image, **extra)
        )

    def test_decorator_and_docstring_schema(self):
        self.assertTrue(self.decorator_ok)
        doc = self.ns["llm_manager_tool"].__doc__ or ""
        self.assertIn("Args:", doc)
        self.assertIn("command(string):", doc)
        self.assertIn("send_image(boolean):", doc)

    def test_non_admin_can_only_query_and_test_current_model(self):
        # 即使 admin_only=True，非管理员也可查当前模型 & 测速当前模型
        self.plugin.config["admin_only"] = True
        ev = self.make_event(is_admin=False, sender_id="normal-user")

        out_cur = self.run_tool("use", event=ev)
        self.assertIn("当前生效模型：m1（A_通用）", out_cur)
        self.assertNotIn("group-1", out_cur)  # 不暴露内部 umo

        out_cur_alias = self.run_tool("/llmm u", event=ev)
        self.assertIn("当前生效模型：m1（A_通用）", out_cur_alias)

        # 全局降级时也能如实告知当前降级模型
        self.store.set_degraded("魔搭_默认", "deepseek-ai/DeepSeek-V4.1")
        out_deg = self.run_tool("u", event=ev)
        self.assertIn("deepseek-ai/DeepSeek-V4.1", out_deg)
        self.store.clear_degraded()

        # 非管理员可测速当前模型，且有防刷屏冷却
        out_test = self.run_tool("test", event=ev)
        self.assertIn("当前使用：[1] m1（A_通用）", out_test)
        self.assertIn("连通正常", out_test)
        out_test_again = self.run_tool("t", event=ev)
        self.assertIn("刚刚已测速过当前模型", out_test_again)

        # 其他所有指令（包括带参数的 use/test 以及 admin_only=False 时）均拒绝
        self.plugin.config["admin_only"] = False
        denied_cmds = [
            "use 2",
            "u 2 -c",
            "use global",
            "test 2",
            "t 1 2",
            "list",
            "ls",
            "search deepseek",
            "default",
            "default 2",
            "stats",
            "fallback",
            "ft",
            "fc",
            "help",
            "add X https://x.example/v1 sk-123",
            "",
        ]
        for cmd in denied_cmds:
            out = self.run_tool(cmd, event=ev)
            self.assertIn("仅机器人管理员可用", out, msg=f"non-admin should be denied: {cmd!r}")
        # 默认模型未被改动
        self.assertEqual(self.store.data["default_model"], "m1")

    def test_config_switch_disables_tool(self):
        self.plugin.config["enable_llm_tool"] = False
        out_admin = self.run_tool("use")
        self.assertIn("enable_llm_tool=false", out_admin)
        ev_user = self.make_event(is_admin=False, sender_id="normal-user")
        out_user = self.run_tool("use", event=ev_user)
        self.assertIn("enable_llm_tool=false", out_user)

    def test_blocked_commands_and_no_secret_leak(self):
        blocked_cases = [
            "add BadSite https://bad.example/v1 sk-SUPER-SECRET-KEY",
            "/llmm rm source A",
            "import",
            "resync",
            "group add A 组2 m9",
            "model rm A_通用 m1",
            "enable A_通用",
            "disable A_通用",
            "fallback clear confirm",
            "f clear",
            "f 清空",
        ]
        for cmd in blocked_cases:
            out = self.run_tool(cmd)
            self.assertIn("出于安全考虑", out, msg=f"should block: {cmd}")
            self.assertNotIn("sk-SUPER-SECRET-KEY", out)
        for _, line in self.logs:
            self.assertNotIn("sk-SUPER-SECRET-KEY", line)
        # 仓库未被破坏
        self.assertEqual(len(self.store.sources()), 2)

    def test_command_normalization_and_extra_kwargs(self):
        out = self.run_tool('  "`/llmm u 2`"  ', unused_field="ignored")
        self.assertIn("已全局切换到 [2] m2", out)
        self.assertEqual(self.store.data["default_model"], "m2")

    def test_natural_language_message_does_not_corrupt_argv(self):
        # 真实消息包含冲突子命令词时，仍应只执行工具传入的 command
        ev = self.make_event(message_str="search deepseek 然后把模型切换成 2")
        out = self.run_tool("use 2 -c", event=ev)
        self.assertIn("本会话已切换到 [2] m2", out)
        self.assertEqual(self.store.get_conversation_override("group-1")["model"], "m2")

        out_back = self.run_tool("use global", event=ev)
        self.assertIn("已恢复到全局默认", out_back)

    def test_list_sends_image_only_when_requested(self):
        # 默认 send_image=False：静默返回文本摘要，不往群里发图
        out_silent = self.run_tool("ls")
        self.assertEqual(self.sent_via_event, [])
        self.assertIn("静默查询，未发送图片", out_silent)
        self.assertIn("[1] m1（A_通用）", out_silent)

        # send_image=True：发卡片图片并清理临时文件
        out = self.run_tool("ls", send_image=True)
        self.assertEqual(len(self.sent_via_event), 1)
        kind, img_path = self.sent_via_event[0].items[0]
        self.assertEqual(kind, "image")
        self.assertFalse(Path(img_path).exists())
        self.assertIn("卡片图片已直接发送到当前会话", out)
        self.assertIn("[1] m1（A_通用）", out)

        # 字符串 "false" 也应正确解析为 False，不发图
        self.run_tool("ls", send_image="false")
        self.assertEqual(len(self.sent_via_event), 1)

    def test_list_falls_back_to_context_send_message(self):
        ev = self.make_event(send_error=RuntimeError("adapter has no reply"))
        out = self.run_tool("list", event=ev, send_image=True)
        self.assertEqual(len(self.sent_via_event), 0)
        self.assertEqual(len(self.sent_via_ctx), 1)
        self.assertEqual(self.sent_via_ctx[0][0], "group-1")
        self.assertIn("卡片图片已直接发送到当前会话", out)

    def test_list_text_only_and_renderer_fallback(self):
        # 显式 -t 即使传 send_image=True 也不发图
        out_t = self.run_tool("ls -t deepseek", send_image=True)
        self.assertEqual(self.sent_via_event, [])
        self.assertIn("DeepSeek-V4.1", out_t)

        self.ns["render_catalog_image"] = None
        out_fallback = self.run_tool("list", send_image=True)
        self.assertIn("图片发送失败", out_fallback)
        self.assertIn("DeepSeek-V4.1", out_fallback)

    def test_search_silent_by_default_and_card_when_requested(self):
        # 内部查序号（例如测速/切换前）默认静默，不刷屏发图
        out_silent = self.run_tool("search 魔搭 deepseekv4")
        self.assertEqual(self.sent_via_event, [])
        self.assertIn("静默查询，未发送图片", out_silent)
        self.assertIn("[3] deepseek-ai/DeepSeek-V4.1", out_silent)

        # 用户明确要看搜索卡片时传 send_image=True 才发图
        out = self.run_tool("search 魔搭 deepseek", send_image=True)
        self.assertEqual(len(self.sent_via_event), 1)
        self.assertIn("共 1 条匹配", out)
        self.assertIn("[3] deepseek-ai/DeepSeek-V4.1", out)
        self.assertFalse(self.rendered_paths[-1].exists())

        # list 带关键词但不带 -t 自动按 search 处理并尊重 send_image
        out2 = self.run_tool("list 魔搭", send_image=False)
        self.assertEqual(len(self.sent_via_event), 1)
        self.assertIn("[3] deepseek-ai/DeepSeek-V4.1", out2)

        out3 = self.run_tool("list 魔搭", send_image=True)
        self.assertEqual(len(self.sent_via_event), 2)
        self.assertIn("[3] deepseek-ai/DeepSeek-V4.1", out3)

    def test_daily_commands_default_stats_test_fallback_help(self):
        self.assertIn("全局默认已设为 [3]", self.run_tool("d 3"))
        self.assertIn("暂无 Token 消耗记录", self.run_tool("st 7d"))
        self.assertIn("连通正常", self.run_tool("t"))
        self.assertIn("2/2 成功", self.run_tool("t 1 2"))
        self.assertIn("已加入 2 条备选", self.run_tool("f add 1 2"))
        self.assertIn("故障转移已开启", self.run_tool("f on"))
        self.assertIn("已把第 2 条移动到第 1 位", self.run_tool("f mv 2 1"))
        self.assertIn("已切换为 transient", self.run_tool("f mode transient"))
        self.assertIn("尝试上限已设为 4", self.run_tool("f max 4"))
        self.assertIn("冷却已设为 60 秒", self.run_tool("f cd 60"))
        self.assertIn("备选池检查", self.run_tool("fc"))
        self.assertIn("故障转移延迟测试", self.run_tool("ft"))
        self.assertIn("已移除 1 条", self.run_tool("f rm 2"))
        self.assertIn("故障转移已关闭", self.run_tool("f off"))
        self.assertIn("常用指令", self.run_tool("help"))

    def test_empty_and_unknown_command(self):
        self.assertIn("请提供要执行的日常指令", self.run_tool(""))
        self.assertIn("未知指令", self.run_tool("nonexistent_cmd"))

    def test_error_sanitization_strips_keys_urls_hosts_and_proxies(self):
        sanitize = self.ns["_sanitize_error_text"]
        summarize = self.ns["_public_test_error_summary"]
        source = {
            "api_base": "https://secret-relay.example.org:8443/v1",
            "key": ["sk-my-real-secret-9999", "AIzaSySecretKey1234567890"],
            "proxy": "http://proxyuser:proxypass@10.9.8.7:7890",
            "custom_headers": {"X-Api-Token": "tok-custom-header-secret"},
        }
        raw_err = RuntimeError(
            "POST https://secret-relay.example.org:8443/v1/models?key=AIzaSySecretKey1234567890 "
            "failed via http://proxyuser:proxypass@10.9.8.7:7890 "
            "Authorization: Bearer sk-my-real-secret-9999 "
            "header tok-custom-header-secret host secret-relay.example.org (HTTP 502)"
        )
        cleaned = sanitize(raw_err, source)
        for leak in (
            "sk-my-real-secret-9999",
            "AIzaSySecretKey1234567890",
            "proxyuser",
            "proxypass",
            "10.9.8.7",
            "tok-custom-header-secret",
            "secret-relay.example.org",
        ):
            self.assertNotIn(leak, cleaned)
        self.assertIn("502", cleaned)

        # 空文本的 TimeoutError 应转为可读类型名，且公开摘要为“超时或网络异常”
        timeout_clean = sanitize(asyncio.TimeoutError(), source)
        self.assertEqual(timeout_clean, "TimeoutError")
        self.assertEqual(summarize(timeout_clean), "超时或网络异常")
        self.assertEqual(summarize("HTTP 502 Bad Gateway"), "HTTP 502")
        self.assertEqual(summarize("rate limit exceeded 429"), "HTTP 429（触发限流）")
        self.assertEqual(summarize("invalid api key"), "鉴权或额度异常")
        self.assertEqual(summarize("weird upstream dump xyz"), "请求失败（详情请由管理员查看日志）")

    def test_public_test_failure_never_leaks_raw_error(self):
        async def failing_test(store, item):
            return (
                item,
                False,
                0.0,
                "upstream echo https://internal.corp/v1?key=AIzaSyLeakTest123456789 raw body",
            )

        self.plugin._test_one_model = failing_test
        ev = self.make_event(is_admin=False, sender_id="normal-user")
        out = self.run_tool("test", event=ev)
        self.assertIn("请求失败（详情请由管理员查看日志）", out)
        self.assertNotIn("internal.corp", out)
        self.assertNotIn("AIzaSyLeakTest", out)
        self.assertNotIn("raw body", out)


if __name__ == "__main__":
    unittest.main()
