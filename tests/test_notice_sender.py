"""验证回执发送器：优先发图片，渲染/字体不可用时回退纯文本。"""
from __future__ import annotations

import ast
import asyncio
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _astrbot_stub  # noqa: E402,F401

SOURCE = Path(__file__).resolve().parents[1] / "main.py"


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
    """让方法内的 `from astrbot.core.message... import MessageChain` 可导入。"""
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


def load_method(namespace) -> None:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    plugin_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LLMManagerPlugin"
    )
    func = next(
        node
        for node in plugin_cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_send_fallback_notice"
    )
    module = ast.Module(body=[func], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)


class FallbackNoticeSenderTest(unittest.TestCase):
    def setUp(self):
        install_chain_stub()
        self.sent: list[FakeMessageChain] = []

        async def send_message(session, chain):
            self.sent.append(chain)
            return True

        self.renderer = lambda notice: self._fake_render(notice)
        self.namespace = {
            "os": os,
            "logger": SimpleNamespace(
                info=lambda *a, **k: None,
                error=lambda *a, **k: None,
                warning=lambda *a, **k: None,
            ),
            "render_notice_image": self.renderer,
        }
        load_method(self.namespace)
        self.plugin = SimpleNamespace(
            context=SimpleNamespace(send_message=send_message)
        )
        self.plugin._send_fallback_notice = MethodType(
            self.namespace["_send_fallback_notice"], self.plugin
        )
        self.paths: list[Path] = []

    def _fake_render(self, notice) -> str:
        fd, path = tempfile.mkstemp(suffix=".png", prefix="notice_test_")
        os.close(fd)
        self.paths.append(Path(path))
        return path

    def test_dict_notice_is_sent_as_image_and_cleaned(self):
        notice = {
            "rows": [{"label": "当前使用", "value": "B/n1"}],
            "text": "已自动降级为 B/n1",
        }
        asyncio.run(self.plugin._send_fallback_notice("s1", notice))

        self.assertEqual(len(self.sent), 1)
        kind, value = self.sent[0].items[0]
        self.assertEqual(kind, "image")
        self.assertFalse(Path(value).exists())  # 发送后删除临时图片

    def test_render_failure_falls_back_to_text(self):
        def broken(notice):
            raise RuntimeError("no font")

        self.plugin._send_fallback_notice.__globals__["render_notice_image"] = broken

        notice = {"rows": [{"label": "x", "value": "y"}], "text": "已自动降级为 y"}
        asyncio.run(self.plugin._send_fallback_notice("s1", notice))

        self.assertEqual(self.sent[0].items, [("text", "已自动降级为 y")])

    def test_renderer_unavailable_uses_text(self):
        self.plugin._send_fallback_notice.__globals__["render_notice_image"] = None
        notice = {"rows": [{"label": "x", "value": "y"}], "text": "已自动降级为 y"}
        asyncio.run(self.plugin._send_fallback_notice("s1", notice))
        self.assertEqual(self.sent[0].items, [("text", "已自动降级为 y")])

    def test_plain_string_notice_still_supported(self):
        asyncio.run(self.plugin._send_fallback_notice("s1", "旧版纯文本回执"))
        self.assertEqual(self.sent[0].items, [("text", "旧版纯文本回执")])

    def test_empty_notice_sends_nothing(self):
        asyncio.run(self.plugin._send_fallback_notice("s1", {"rows": []}))
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()