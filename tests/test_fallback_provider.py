"""虚拟 Provider 故障转移、错误分类、冷却与 sticky 测试。"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _astrbot_stub  # noqa: E402,F401

from astrbot_plugin_llm_manager import manager_provider  # noqa: E402
from astrbot_plugin_llm_manager.manager_provider import (  # noqa: E402
    _classify_error,
    _extract_retry_after_seconds,
)
from astrbot_plugin_llm_manager.store import Store  # noqa: E402


class HTTPError(Exception):
    def __init__(self, status: int, message: str = "") -> None:
        self.status_code = status
        super().__init__(message or f"http {status}")


class FakeBackend:
    text_failures: dict[str, object] = {}
    stream_failures: dict[str, object] = {}
    test_failures: dict[str, object] = {}
    text_reply: object | None = None
    calls: list[tuple[str, str, str]] = []
    probes: list[str] = []
    probe_gate: asyncio.Event | None = None
    kwargs_log: list[dict] = []
    instances: list["FakeBackend"] = []
    #: 调用与回执的共享时间线，用于断言“回执早于 LLM 回复”
    events: list[str] = []

    def __init__(self, cfg, settings) -> None:
        self.provider_config = dict(cfg)
        self.provider_settings = settings
        self.model = str(cfg.get("model") or "")
        FakeBackend.instances.append(self)

    def set_model(self, model: str) -> None:
        self.model = str(model)

    async def text_chat(self, **kwargs):
        model = str(kwargs.get("model") or self.model)
        FakeBackend.calls.append(
            ("text", str(self.provider_config.get("id", "")), model)
        )
        FakeBackend.events.append(f"call:{model}")
        FakeBackend.kwargs_log.append(dict(kwargs))
        failure = FakeBackend.text_failures.get(model)
        if failure is not None:
            raise failure() if callable(failure) else failure
        if FakeBackend.text_reply is not None:
            return FakeBackend.text_reply
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)
        )

    async def text_chat_stream(self, **kwargs):
        model = str(kwargs.get("model") or self.model)
        FakeBackend.calls.append(
            ("stream", str(self.provider_config.get("id", "")), model)
        )
        FakeBackend.events.append(f"call:{model}")
        FakeBackend.kwargs_log.append(dict(kwargs))
        failure = FakeBackend.stream_failures.get(model)
        if failure == "before":
            raise HTTPError(503)
        yield "ok"
        if failure == "after":
            raise HTTPError(503)
        yield SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=4, total_tokens=11)
        )

    async def test(self) -> bool:
        model = str(self.model)
        FakeBackend.probes.append(model)
        FakeBackend.events.append(f"probe:{model}")
        if FakeBackend.probe_gate is not None:
            await FakeBackend.probe_gate.wait()
        failure = FakeBackend.test_failures.get(model)
        if failure is None:
            failure = FakeBackend.text_failures.get(model)
        if failure is not None:
            raise failure() if callable(failure) else failure
        return True


class FailoverProviderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "backends.json")
        self.store.add_source("A", "https://a.example/v1", "ka", stype="fake")
        self.store.add_instance("A", "通用", ["m1", "m2"])
        self.store.add_source("B", "https://b.example/v1", "kb", stype="fake")
        self.store.add_instance("B", "通用", ["n1"])
        self.store.set_default("m1")
        manager_provider.set_store(self.store)
        manager_provider.provider_cls_map["fake"] = SimpleNamespace(
            cls_type=FakeBackend
        )
        manager_provider.set_fallback_timeout(None)
        self.addCleanup(manager_provider.set_fallback_timeout, None)
        FakeBackend.text_failures = {}
        FakeBackend.stream_failures = {}
        FakeBackend.test_failures = {}
        FakeBackend.text_reply = None
        FakeBackend.calls = []
        FakeBackend.probes = []
        FakeBackend.probe_gate = None
        FakeBackend.kwargs_log = []
        FakeBackend.instances = []
        FakeBackend.events = []
        manager_provider.reset_notice_state()
        manager_provider.set_degrade_notify(True)
        self.notices: list[tuple[str, dict]] = []

        async def fake_sender(umo: str, notice) -> None:
            self.notices.append((umo, notice))
            FakeBackend.events.append("notice")

        manager_provider.set_notice_sender(fake_sender)
        self.addCleanup(manager_provider.set_notice_sender, None)
        self.provider = manager_provider.LLMManagerProvider(
            {"model": "main", "type": "llm_manager"}, {}
        )

    def enable_pool(self, targets=("2", "B_通用/n1"), mode="transient", max_attempts=3):
        self.store.add_fallback_targets(list(targets))
        self.store.set_fallback_enabled(True)
        self.store.set_fallback_mode(mode)
        self.store.set_fallback_max(max_attempts)

    def set_modalities(self, model: str, modalities: list[str]) -> None:
        for inst in self.store.instances():
            for entry in inst.get("models", []):
                if entry["name"] == model:
                    entry["modalities"] = list(modalities)
        self.store.save()

    def test_non_stream_falls_back_before_output(self):
        self.enable_pool()
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        response = asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertIsNotNone(response)
        self.assertEqual(
            [call[2] for call in FakeBackend.calls], ["m1", "m2"]
        )
        self.assertEqual(self.store.stats.record_count(), 1)
        self.assertEqual(self.store.stats.fallback_calls(1), 1)
        self.assertTrue(self.store.is_cooling("A_通用", "m1", "A"))
        self.assertFalse(self.store.is_cooling("A_通用", "m2", "A"))

        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi"))
        self.assertEqual(
            [call[2] for call in FakeBackend.calls], ["m1", "m2"],
            "主模型每轮都先探测一次，恢复后不会继续被冷却跳过",
        )

    def test_cooling_fallback_is_skipped(self):
        self.enable_pool()
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        FakeBackend.text_failures["m2"] = lambda: HTTPError(503)
        FakeBackend.text_failures["n1"] = lambda: HTTPError(503)

        with self.assertRaises(HTTPError):
            asyncio.run(self.provider.text_chat(prompt="hi"))
        self.assertEqual(
            [call[2] for call in FakeBackend.calls], ["m1", "m2", "n1"]
        )

        FakeBackend.text_failures = {}
        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi"))
        self.assertEqual(
            [call[2] for call in FakeBackend.calls], ["m1"],
            "冷却中的备选应被跳过，主模型成功后不再尝试备选",
        )

    def test_non_retryable_error_does_not_fall_back(self):
        self.enable_pool()
        FakeBackend.text_failures["m1"] = lambda: HTTPError(400)

        with self.assertRaises(HTTPError):
            asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1"])
        self.assertFalse(self.store.is_cooling("A_通用", "m1", "A"))
        self.assertEqual(self.store.stats.record_count(), 0)

    def test_auth_error_cools_source_and_switches_source(self):
        self.enable_pool()
        FakeBackend.text_failures["m1"] = lambda: HTTPError(401)

        asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual(
            [call[2] for call in FakeBackend.calls], ["m1", "n1"]
        )
        self.assertTrue(self.store.is_cooling("A_通用", "m2", "A"))
        self.assertFalse(self.store.is_cooling("B_通用", "n1", "B"))
        self.assertEqual(self.store.stats.fallback_calls(1), 1)

    def test_capability_mismatch_skips_fallback(self):
        self.set_modalities("m1", ["text", "image"])
        self.set_modalities("m2", ["text"])
        self.set_modalities("n1", ["text"])
        self.enable_pool()
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        with self.assertRaises(HTTPError):
            asyncio.run(
                self.provider.text_chat(prompt="hi", image_urls=["data:image/png;base64,x"])
            )

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1"])

    def test_stream_falls_back_before_first_chunk(self):
        self.enable_pool()
        FakeBackend.stream_failures["m1"] = "before"

        async def collect():
            return [chunk async for chunk in self.provider.text_chat_stream(
                prompt="hi", session_id="s1"
            )]

        chunks = asyncio.run(collect())
        strings = [c for c in chunks if isinstance(c, str)]
        self.assertEqual(strings, ["ok"])
        self.assertEqual(len(self.notices), 1)
        self.assertIn("已自动降级为 A_通用/m2", self.notices[0][1]["text"])
        self.assertEqual(
            [call[2] for call in FakeBackend.calls], ["m1", "m2"]
        )
        self.assertEqual(self.store.stats.record_count(), 1)
        self.assertEqual(self.store.stats.total_tokens(1), 11)
        self.assertEqual(self.store.stats.fallback_calls(1), 1)

    def test_stream_does_not_fall_back_after_first_chunk(self):
        self.enable_pool()
        FakeBackend.stream_failures["m1"] = "after"

        async def collect():
            return [chunk async for chunk in self.provider.text_chat_stream(prompt="hi")]

        with self.assertRaises(HTTPError):
            asyncio.run(collect())
        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1"])
        self.assertEqual(self.store.stats.record_count(), 0)

    def test_sticky_degrades_globally_for_all_sessions(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "m2"])
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "A_通用", "model": "m2"},
        )
        self.assertIsNone(self.store.get_conversation_override("sess-1"))
        self.assertEqual(self.store.data["default_model"], "m1")

        # 其他会话不必再探测主模型，直接使用全局降级目标
        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-2"))
        self.assertEqual([call[2] for call in FakeBackend.calls], ["m2"])

    def test_degraded_target_without_image_capability_falls_through_to_pool(self):
        self.store.add_models("A_通用", ["m3"])
        self.set_modalities("m1", ["text", "image", "tool_use"])
        self.set_modalities("m2", ["text", "tool_use"])
        self.set_modalities("m3", ["text", "image", "tool_use"])
        self.enable_pool(targets=("2", "3"), mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        # 先由文本请求建立全局降级：m1 -> m2
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual(self.store.degraded_model()["model"], "m2")

        # 图片请求：m2 不支持图片，本次不能粘滞到它，应沿能力匹配的池继续
        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(
            prompt="hi", session_id="sess-2", image_urls=["https://img.example/a.png"]
        ))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "m3"])

    def test_sticky_cascades_to_next_pool_entry(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))

        # 降级目标也失败：继续沿备选池下移，并更新全局降级
        FakeBackend.text_failures["m2"] = lambda: HTTPError(503)
        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-2"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m2", "n1"])
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "B_通用", "model": "n1"},
        )

    def test_degraded_target_cooling_switches_to_next_pool_entry(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual(self.store.degraded_model()["model"], "m2")

        # 降级目标 m2 也失败进入冷却：下一轮不应再等它超时，直接换下一个
        self.store.mark_cooldown("A_通用", "m2", "A", 120, "model")
        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-2"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["n1"])
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "B_通用", "model": "n1"},
        )

    def test_sticky_reverts_after_primary_background_probe_succeeds(self):
        async def scenario():
            self.enable_pool(mode="sticky")
            FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
            await self.provider.text_chat(prompt="hi", session_id="sess-1")
            self.assertEqual(self.store.degraded_model()["model"], "m2")

            # 主模型冷却到期且已恢复：当前请求先秒走备用 m2，同时后台静默探活 m1
            self.store.reset_cooldowns()
            FakeBackend.text_failures = {}
            FakeBackend.calls = []
            FakeBackend.probes = []
            await self.provider.text_chat(prompt="hi", session_id="sess-1")
            self.assertEqual([call[2] for call in FakeBackend.calls], ["m2"])

            # 等待后台探活完成：应自动清除降级并恢复主模型
            if self.provider._probe_tasks:
                await asyncio.gather(*list(self.provider._probe_tasks))
            self.assertEqual(FakeBackend.probes, ["m1"])
            self.assertIsNone(self.store.degraded_model())

            # 下一轮直接回到主模型
            FakeBackend.calls = []
            await self.provider.text_chat(prompt="hi", session_id="sess-1")
            self.assertEqual([call[2] for call in FakeBackend.calls], ["m1"])

        asyncio.run(scenario())

    def test_sticky_failed_background_probe_keeps_degrade_and_backs_off(self):
        async def scenario():
            self.enable_pool(mode="sticky")
            FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
            await self.provider.text_chat(prompt="hi", session_id="sess-1")
            self.assertEqual(self.store.fail_streak("A_通用", "m1", "A"), 1)

            # 模拟第一轮冷却结束（保留连续失败计数，模拟真实时间流逝）
            self.store._model_cooldowns.clear()
            FakeBackend.calls = []
            FakeBackend.probes = []

            # 主模型依然故障：当前用户请求秒走 m2 无卡顿，后台探活失败后指数退避到 240s
            await self.provider.text_chat(prompt="hi", session_id="sess-1")
            self.assertEqual([call[2] for call in FakeBackend.calls], ["m2"])
            if self.provider._probe_tasks:
                await asyncio.gather(*list(self.provider._probe_tasks))

            self.assertEqual(FakeBackend.probes, ["m1"])
            self.assertEqual(self.store.degraded_model()["model"], "m2")
            self.assertEqual(self.store.fail_streak("A_通用", "m1", "A"), 2)
            self.assertGreater(self.store.cooldown_remaining("A_通用", "m1", "A"), 180)

        asyncio.run(scenario())

    def test_concurrent_requests_spawn_only_one_background_probe(self):
        async def scenario():
            self.enable_pool(mode="sticky")
            FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
            await self.provider.text_chat(prompt="hi", session_id="sess-1")

            self.store.reset_cooldowns()
            FakeBackend.text_failures = {}
            FakeBackend.calls = []
            FakeBackend.probes = []
            gate = asyncio.Event()
            FakeBackend.probe_gate = gate

            # 3 个会话并发到达：全部秒走备用，且只发起 1 次后台探活
            await asyncio.gather(
                self.provider.text_chat(prompt="hi", session_id="s1"),
                self.provider.text_chat(prompt="hi", session_id="s2"),
                self.provider.text_chat(prompt="hi", session_id="s3"),
            )
            self.assertEqual([call[2] for call in FakeBackend.calls], ["m2", "m2", "m2"])
            self.assertEqual(len(self.provider._probe_tasks), 1)
            self.assertTrue(self.store.is_probing("A_通用", "m1"))

            gate.set()
            await asyncio.gather(*list(self.provider._probe_tasks))
            self.assertEqual(FakeBackend.probes, ["m1"])
            self.assertFalse(self.store.is_probing("A_通用", "m1"))
            self.assertIsNone(self.store.degraded_model())

        asyncio.run(scenario())

    def test_degrade_notice_on_fallback_and_no_repeat(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))
        self.assertEqual(reply, "answer")
        self.assertEqual(len(self.notices), 1)
        umo, notice = self.notices[0]
        self.assertEqual(umo, "s1")
        text = notice["text"]
        self.assertIn("主模型 A_通用/m1 请求失败（HTTP 503）", text)
        self.assertIn("已自动降级为 A_通用/m2", text)
        self.assertNotIn("本条由", text)
        # 只发一条回执，且出现在最终模型成功之后、回复返回之前
        self.assertEqual(FakeBackend.events, ["call:m1", "call:m2", "notice"])

        # 后续消息直接走降级目标，不再重复提示
        FakeBackend.calls = []
        FakeBackend.events = []
        self.notices.clear()
        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))
        self.assertEqual(reply, "answer")
        self.assertEqual(self.notices, [])

    def test_degrade_notice_on_pool_cascade(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        FakeBackend.text_failures["m2"] = lambda: HTTPError(503)
        self.notices.clear()
        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        self.assertEqual(reply, "answer")
        self.assertEqual(len(self.notices), 1)
        text = self.notices[0][1]["text"]
        self.assertIn("备选 A_通用/m2 不可用（HTTP 503）", text)
        self.assertIn("已自动降级为 B_通用/n1", text)

    def test_degrade_notice_single_card_for_multi_hop(self):
        """一次请求连跳多个候选也只发一条，内容以最终模型为准。"""
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        FakeBackend.text_failures["m2"] = lambda: HTTPError(401)

        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        self.assertEqual(reply, "answer")
        self.assertEqual(len(self.notices), 1)
        notice = self.notices[0][1]
        self.assertEqual(notice["kind"], "degrade")
        self.assertEqual(notice["rows"][0]["value"], "B_通用/n1")
        self.assertIn("已自动降级为 B_通用/n1", notice["text"])
        skipped = [row for row in notice["rows"] if row["label"] == "已跳过"]
        self.assertEqual(len(skipped), 1)
        self.assertIn("A_通用/m2", skipped[0]["value"])
        self.assertIn("HTTP 401", skipped[0]["value"])
        self.assertEqual(
            FakeBackend.events,
            ["call:m1", "call:m2", "call:n1", "notice"],
        )

    def test_degrade_notice_on_recovery(self):
        async def scenario():
            self.enable_pool(mode="sticky")
            FakeBackend.text_reply = "answer"
            FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
            await self.provider.text_chat(prompt="hi", session_id="s1")

            self.store.reset_cooldowns()
            FakeBackend.text_failures = {}
            self.notices.clear()
            # 首次到期：当前请求走备用，同时后台探活成功并解除降级
            reply1 = await self.provider.text_chat(prompt="hi", session_id="s1")
            self.assertEqual(reply1, "answer")
            self.assertEqual(self.notices, [])
            if self.provider._probe_tasks:
                await asyncio.gather(*list(self.provider._probe_tasks))
            self.assertIsNone(self.store.degraded_model())

            # 下一轮切回主模型并发送绿色“主模型已恢复”回执
            reply2 = await self.provider.text_chat(prompt="hi", session_id="s1")
            self.assertEqual(reply2, "answer")
            self.assertEqual(len(self.notices), 1)
            text = self.notices[0][1]["text"]
            self.assertIn("主模型 A_通用/m1 已恢复", text)
            self.assertIn("已自动切回主模型", text)

        asyncio.run(scenario())

    def test_degrade_notice_can_be_disabled(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        manager_provider.set_degrade_notify(False)

        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        self.assertEqual(reply, "answer")
        self.assertEqual(self.notices, [])
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "A_通用", "model": "m2"},
        )

    def test_degrade_notice_works_in_transient_without_spam(self):
        self.enable_pool(mode="transient")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        first = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))
        self.assertEqual(first, "answer")
        self.assertEqual(len(self.notices), 1)
        self.assertIn("已自动降级为 A_通用/m2", self.notices[0][1]["text"])

        # 主模型仍不可用：每轮都降级到同一个备选，不重复提示
        self.notices.clear()
        second = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))
        self.assertEqual(second, "answer")
        self.assertEqual(self.notices, [])

        # 主模型恢复后提示一次
        FakeBackend.text_failures = {}
        third = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))
        self.assertEqual(third, "answer")
        self.assertEqual(len(self.notices), 1)
        self.assertIn("已恢复", self.notices[0][1]["text"])

    def test_degrade_notice_skips_manual_session(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        self.store.set_conversation_override("s1", "B_通用/n1")

        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        self.assertEqual(reply, "answer")
        self.assertEqual(self.notices, [])

    def test_stream_notice_sent_before_first_chunk(self):
        self.enable_pool(mode="sticky")
        FakeBackend.stream_failures["m1"] = "before"

        async def collect():
            return [chunk async for chunk in self.provider.text_chat_stream(
                prompt="hi", session_id="s1"
            )]

        text = "".join(c for c in asyncio.run(collect()) if isinstance(c, str))

        self.assertEqual(text, "ok")
        self.assertEqual(len(self.notices), 1)
        self.assertIn("主模型 A_通用/m1 请求失败（HTTP 503）", self.notices[0][1]["text"])
        self.assertIn("已自动降级为 A_通用/m2", self.notices[0][1]["text"])
        # 首个可见 chunk 之前发出回执
        self.assertEqual(FakeBackend.events, ["call:m1", "call:m2", "notice"])

    def test_degrade_notice_leaves_llm_response_untouched(self):
        """回执独立发送，不得改写 LLMResponse 的 result_chain 或正文。"""
        self.enable_pool(mode="sticky")
        response = SimpleNamespace(
            result_chain=SimpleNamespace(chain=[]),
            _completion_text="answer",
        )
        FakeBackend.text_reply = response
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        result = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        self.assertIs(result, response)
        self.assertEqual(response.result_chain.chain, [])
        self.assertEqual(response._completion_text, "answer")
        self.assertEqual(len(self.notices), 1)

    def test_degrade_notice_skipped_without_session(self):
        """标题生成/图片描述等没有 umo 的调用不应发回执。"""
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        reply = asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual(reply, "answer")
        self.assertEqual(self.notices, [])

    def test_notice_sender_failure_does_not_break_reply(self):
        """平台发送失败只记日志，不能把对话搞挂。"""
        self.enable_pool(mode="sticky")
        FakeBackend.text_reply = "answer"
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        async def broken(umo: str, text: str) -> None:
            raise RuntimeError("platform unavailable")

        manager_provider.set_notice_sender(broken)
        reply = asyncio.run(self.provider.text_chat(prompt="hi", session_id="s1"))

        self.assertEqual(reply, "answer")

    def test_move_pool_clears_degraded_and_applies_new_order(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "A_通用", "model": "m2"},
        )

        # 把 m2 挪到池尾：全局降级应被清除，下一次请求按新顺序 n1 优先
        self.assertTrue(self.store.move_fallback(1, 2))
        self.assertIsNone(self.store.degraded_model())

        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "n1"])

    def test_new_pool_entry_moved_before_degraded_takes_over(self):
        """复现：降级到旧备选后，新增模型并调到它前面，应立即改用新模型。"""
        self.enable_pool(mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual(self.store.degraded_model()["model"], "m2")

        self.store.add_models("A_通用", ["m3"])  # 目录里新增一个模型
        self.store.add_fallback_targets(["3"])  # 按序号追加 m3
        self.assertTrue(self.store.move_fallback(3, 1))  # 提到 m2 之前        self.assertIsNone(self.store.degraded_model())

        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "m3"])
        self.assertEqual(self.store.degraded_model()["model"], "m3")

    def test_move_pool_clears_stale_cooldown_so_new_order_applies(self):
        self.enable_pool()
        self.store.mark_cooldown("B_通用", "n1", "B", 120, "model")
        self.assertTrue(self.store.move_fallback(1, 2))
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi"))
        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "n1"])

    def test_failover_logs_candidate_chain_and_cooling_skip(self):
        self.enable_pool()
        self.store.mark_cooldown("B_通用", "n1", "B", 120, "model")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        FakeBackend.text_failures["m2"] = lambda: HTTPError(503)

        records: list[tuple[str, str]] = []
        fake_logger = SimpleNamespace(
            info=lambda msg, *a: records.append(("info", msg % a)),
            debug=lambda msg, *a: records.append(("debug", msg % a)),
            warning=lambda msg, *a: None,
        )
        original = manager_provider.logger
        manager_provider.logger = fake_logger
        self.addCleanup(setattr, manager_provider, "logger", original)

        with self.assertRaises(HTTPError):
            asyncio.run(self.provider.text_chat(prompt="hi"))

        info_messages = [text for level, text in records if level == "info"]
        self.assertTrue(
            any("候选顺序" in m and "冷却" in m for m in info_messages),
            info_messages,
        )
        self.assertTrue(
            any("跳过冷却中的候选" in m and "剩余" in m for m in info_messages),
            info_messages,
        )

    def test_sticky_does_not_overwrite_user_session_choice(self):
        self.enable_pool(mode="sticky")
        self.store.set_conversation_override("sess-1", "B_通用/n1")
        FakeBackend.text_failures["n1"] = lambda: HTTPError(503)

        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual([call[2] for call in FakeBackend.calls], ["n1", "m2"])

        override = self.store.get_conversation_override("sess-1")
        self.assertEqual(override["model"], "n1")
        self.assertNotIn("origin", override)
        # 手动会话的降级不写入全局降级状态
        self.assertIsNone(self.store.degraded_model())

    def test_manual_session_choice_wins_over_global_degrade(self):
        self.enable_pool(mode="sticky")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "A_通用", "model": "m2"},
        )

        self.store.set_conversation_override("sess-2", "B_通用/n1")
        FakeBackend.calls = []
        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-2"))

        # 手动切换优先于全局降级，且不会清除全局降级
        self.assertEqual([call[2] for call in FakeBackend.calls], ["n1"])
        self.assertEqual(
            self.store.degraded_model(),
            {"instance_id": "A_通用", "model": "m2"},
        )

    def test_user_override_is_not_auto_released(self):
        self.enable_pool(mode="sticky")
        self.store.set_conversation_override("sess-1", "m2")

        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m2"])
        override = self.store.get_conversation_override("sess-1")
        self.assertEqual(override["model"], "m2")
        self.assertNotIn("origin", override)
        self.assertIsNone(self.store.degraded_model())

    def test_transient_does_not_write_override(self):
        self.enable_pool(mode="transient")
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        asyncio.run(self.provider.text_chat(prompt="hi", session_id="sess-1"))

        self.assertIsNone(self.store.get_conversation_override("sess-1"))
        self.assertIsNone(self.store.degraded_model())
        self.assertEqual(self.store.data["default_model"], "m1")

    def test_max_attempts_caps_calls(self):
        self.enable_pool(max_attempts=2)
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)
        FakeBackend.text_failures["m2"] = lambda: HTTPError(503)

        with self.assertRaises(HTTPError):
            asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "m2"])

    def test_all_cooling_fail_open_tries_once(self):
        self.enable_pool()
        self.store.mark_cooldown("A_通用", "m1", "A", 60, "source")
        self.store.mark_cooldown("A_通用", "m2", "A", 60, "source")
        self.store.mark_cooldown("B_通用", "n1", "B", 60, "source")

        asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1"])
        self.assertEqual(self.store.stats.record_count(), 1)

    def test_disabled_fallback_keeps_old_behavior(self):
        FakeBackend.text_failures["m1"] = lambda: HTTPError(503)

        with self.assertRaises(HTTPError):
            asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1"])
        self.assertFalse(self.store.is_cooling("A_通用", "m1", "A"))

    def test_fast_switch_limits_core_retries_to_one(self):
        self.enable_pool()

        asyncio.run(self.provider.text_chat(prompt="hi", request_max_retries=5))

        self.assertEqual(FakeBackend.kwargs_log[-1]["request_max_retries"], 1)

    def test_fast_switch_applies_to_stream(self):
        self.enable_pool()

        async def collect():
            return [chunk async for chunk in self.provider.text_chat_stream(
                prompt="hi", request_max_retries=5
            )]

        asyncio.run(collect())
        self.assertEqual(FakeBackend.kwargs_log[-1]["request_max_retries"], 1)

    def test_core_retries_pass_through_without_fallback(self):
        asyncio.run(self.provider.text_chat(prompt="hi", request_max_retries=5))

        self.assertEqual(FakeBackend.kwargs_log[-1]["request_max_retries"], 5)

    def test_core_retries_pass_through_with_single_candidate(self):
        self.enable_pool(targets=("B_通用/n1",))
        self.store.set_instance_enabled("B_通用", False)

        asyncio.run(self.provider.text_chat(prompt="hi", request_max_retries=5))

        self.assertEqual(FakeBackend.kwargs_log[-1]["request_max_retries"], 5)

    def test_fallback_timeout_overrides_delegated_backend(self):
        manager_provider.set_fallback_timeout(90)
        self.enable_pool()

        asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual(FakeBackend.instances[-1].provider_config["timeout"], 90)

    def test_fallback_timeout_not_applied_without_candidates(self):
        manager_provider.set_fallback_timeout(90)

        asyncio.run(self.provider.text_chat(prompt="hi"))

        self.assertEqual(FakeBackend.instances[-1].provider_config["timeout"], 120)

    def test_http_400_gateway_model_unavailable_falls_back_on_same_source(self):
        class BadRequestError(HTTPError):
            pass

        self.enable_pool()
        FakeBackend.text_failures["m1"] = lambda: BadRequestError(
            400,
            "Error code: 400 - {'error': {'code': 'model_unavailable', "
            "'gateway_hint': 'model_blocked: 1 account(s) cooling down; "
            "upstream: 6004 model rate limit', "
            "'message': 'model is unavailable on every account (per-model cooldown), "
            "try another model', 'type': 'api_error'}}",
        )

        response = asyncio.run(
            self.provider.text_chat(prompt="hi", session_id="s-400")
        )
        self.assertIsNotNone(response)
        # 只冷却当前模型，同源备选 m2 仍应被立即尝试并成功
        self.assertEqual([call[2] for call in FakeBackend.calls], ["m1", "m2"])
        self.assertTrue(self.store.is_cooling("A_通用", "m1", "A"))
        self.assertFalse(self.store.is_cooling("A_通用", "m2", "A"))
        self.assertEqual(len(self.notices), 1)
        self.assertIn("模型冷却或不可用", self.notices[0][1]["text"])

    def test_upstream_unblock_timestamp_sets_exact_cooldown(self):
        class BadRequestError(HTTPError):
            pass

        self.enable_pool(mode="sticky")
        unblock_at = (
            datetime.now(timezone.utc) + timedelta(minutes=30)
        ).isoformat(timespec="seconds")
        FakeBackend.text_failures["m1"] = lambda: BadRequestError(
            400,
            f"{{'error': {{'code': 'model_unavailable', "
            f"'gateway_hint': 'earliest unblock at {unblock_at}'}}}}",
        )

        asyncio.run(self.provider.text_chat(prompt="hi", session_id="s-unblock"))
        remaining = self.store.cooldown_remaining("A_通用", "m1", "A")
        self.assertGreaterEqual(remaining, 1700)
        self.assertLessEqual(remaining, 1850)


class ErrorClassifierTest(unittest.TestCase):
    def test_extract_retry_after_seconds(self):
        base = datetime(2026, 12, 25, 14, 44, 0, tzinfo=timezone(timedelta(hours=8)))
        iso_err = RuntimeError(
            "gateway_hint: earliest unblock at 2026-12-25T16:28:06+08:00"
        )
        self.assertEqual(_extract_retry_after_seconds(iso_err, now=base), 6246)

        hdr_err = RuntimeError("429")
        hdr_err.response = SimpleNamespace(headers={"Retry-After": "300"})
        self.assertEqual(_extract_retry_after_seconds(hdr_err, now=base), 300)

        en_err = RuntimeError("Please try again in 5 minutes.")
        self.assertEqual(_extract_retry_after_seconds(en_err, now=base), 300)

        zh_err = RuntimeError("模型限流，1小时44分后解封")
        self.assertEqual(_extract_retry_after_seconds(zh_err, now=base), 6240)

        past_err = RuntimeError("earliest unblock at 2026-12-25T14:00:00+08:00")
        self.assertIsNone(_extract_retry_after_seconds(past_err, now=base))
    def test_status_codes(self):
        self.assertEqual(_classify_error(HTTPError(503))[:2], (True, "model"))
        self.assertEqual(_classify_error(HTTPError(502, "502 Bad Gateway")), (True, "model", "server_502"))
        self.assertEqual(_classify_error(HTTPError(401))[:2], (True, "source"))
        self.assertEqual(_classify_error(HTTPError(429, "rate limit exceeded")), (True, "source", "source_429"))
        self.assertEqual(_classify_error(HTTPError(404))[:2], (True, "model"))
        self.assertEqual(_classify_error(HTTPError(400))[:2], (False, ""))

    def test_gateway_wrapped_http_400_errors(self):
        class BadRequestError(HTTPError):
            pass

        # 中转网关把模型冷却/频控/无渠道包成 HTTP 400 时应触发模型级降级
        self.assertEqual(
            _classify_error(
                BadRequestError(
                    400,
                    "{'error': {'code': 'model_unavailable', "
                    "'message': 'model is unavailable on every account (per-model cooldown)'}}",
                )
            ),
            (True, "model", "model_unavailable"),
        )
        self.assertEqual(
            _classify_error(
                BadRequestError(400, '{"code":6004,"msg":"usage exceeds frequency limit"}')
            ),
            (True, "model", "rate_limit"),
        )
        self.assertEqual(
            _classify_error(BadRequestError(400, "当前分组无可用渠道")),
            (True, "model", "model_unavailable"),
        )
        self.assertEqual(
            _classify_error(BadRequestError(400, "upstream service overloaded")),
            (True, "model", "server_error"),
        )
        # 真正参数错误 / 上下文超长 / 内容安全仍不重试
        self.assertEqual(
            _classify_error(BadRequestError(400, "invalid parameter: temperature")),
            (False, "", "bad_request"),
        )
        self.assertFalse(
            _classify_error(BadRequestError(400, "maximum context length exceeded"))[0]
        )
        self.assertFalse(
            _classify_error(BadRequestError(400, "content policy violation"))[0]
        )

    def test_message_patterns(self):
        self.assertFalse(_classify_error(ValueError("maximum context length exceeded"))[0])
        self.assertFalse(_classify_error(ValueError("content policy violation"))[0])
        self.assertEqual(
            _classify_error(ValueError("model not found"))[:2], (True, "model")
        )
        self.assertEqual(
            _classify_error(ValueError("invalid api key"))[:2], (True, "source")
        )
        self.assertEqual(
            _classify_error(TimeoutError("request timed out"))[:2], (True, "source")
        )
        self.assertFalse(_classify_error(ValueError("something odd"))[0])


if __name__ == "__main__":
    unittest.main()
