"""验证 /llmm fallback 指令的参数解析、权限与输出。"""
from __future__ import annotations

import ast
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _astrbot_stub  # noqa: E402,F401

from astrbot_plugin_llm_manager.store import Store  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1] / "main.py"


def load_commands(store):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    wanted_functions = {
        "_command_argv", "_fallback_usage", "_parse_pool_indexes",
        "_render_fallback", "_modality_mark", "_apply_fallback_config",
        "_store_api_problems",
    }
    helpers = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted_functions
    ]
    plugin = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LLMManagerPlugin"
    )
    command = next(
        node for node in plugin.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "llm_fallback"
    )
    command.decorator_list = []
    module = ast.Module(body=[*helpers, command], type_ignores=[])
    namespace = {
        "AstrMessageEvent": object,
        "Store": Store,
        "asyncio": asyncio,
        "get_store": lambda: store,
        "REQUIRED_STORE_API_VERSION": 1,
        "_REQUIRED_STORE_METHODS": (
            "degraded_model",
            "set_degraded",
            "clear_degraded",
            "route_entry",
            "refresh_if_changed",
        ),
        "logger": SimpleNamespace(
            warning=lambda *args: None, info=lambda *args: None
        ),
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


class FallbackCommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "backends.json")
        self.store.add_source("A", "https://a.example/v1", "ka", stype="fake")
        self.store.add_instance("A", "通用", ["m1", "m2", "m3"])
        self.store.add_source("B", "https://b.example/v1", "kb", stype="fake")
        self.store.add_instance("B", "通用", ["n1"])
        self.store.set_default("m1")
        self.ns = load_commands(self.store)
        self.is_admin = True
        self.plugin = SimpleNamespace(
            _deny_if_not_admin=lambda event: None,
            _is_bot_admin=lambda event: self.is_admin,
        )

    def run_command(self, message):
        event = SimpleNamespace(
            message_str=message,
            unified_msg_origin="test",
            plain_result=lambda text: text,
        )

        async def collect():
            return [item async for item in self.ns["llm_fallback"](self.plugin, event)]

        return asyncio.run(collect())

    def test_status_before_configuration(self):
        output, = self.run_command("/llmm fallback")
        self.assertIn("故障转移：关闭", output)
        self.assertIn("模式：sticky", output)
        self.assertIn("备选池为空", output)

    def test_status_shows_primary_catalog_number(self):
        output, = self.run_command("/llmm fallback")
        self.assertIn("主模型：[1] A_通用/m1", output)

    def test_status_shows_global_degrade(self):
        self.run_command("/llmm fallback add 2")
        self.store.set_degraded("A_通用", "m2")
        output, = self.run_command("/llmm fallback")
        self.assertIn("全局降级：A_通用/m2", output)

    def test_apply_fallback_config_from_plugin_config(self):
        apply = self.ns["_apply_fallback_config"]
        apply(self.store, {"fallback_mode": "transient", "fallback_cooldown_seconds": 300})
        fb = self.store.fallback_config()
        self.assertEqual(fb["mode"], "transient")
        self.assertEqual(fb["cooldown_seconds"], 300)

        # 非法值与缺省键保持现状不变
        apply(self.store, {"fallback_mode": "weird", "fallback_cooldown_seconds": "x"})
        self.assertEqual(fb["mode"], "transient")
        self.assertEqual(fb["cooldown_seconds"], 300)
        apply(self.store, {})
        self.assertEqual(fb["mode"], "transient")
        self.assertEqual(fb["cooldown_seconds"], 300)

        # 越界冷却值被拒绝，仍保持现状
        apply(self.store, {"fallback_cooldown_seconds": 99999})
        self.assertEqual(fb["cooldown_seconds"], 300)

    def test_add_targets_and_enable(self):
        output, = self.run_command("/llmm fallback add 2 3")
        self.assertIn("已加入 2 条备选", output)
        self.assertIn("1. A_通用/m2", output)
        self.assertIn("2. A_通用/m3", output)
        self.assertEqual(
            [e["model"] for e in self.store.fallback_config()["pool"]], ["m2", "m3"]
        )

        output, = self.run_command("/llmm fallback on")
        self.assertIn("故障转移已开启", output)
        self.assertTrue(self.store.fallback_config()["enabled"])

    def test_enable_empty_pool_rejected(self):
        output, = self.run_command("/llmm fallback on")
        self.assertIn("备选池为空，无法开启", output)
        self.assertFalse(self.store.fallback_config()["enabled"])

    def test_rm_supports_ranges(self):
        self.run_command("/llmm fallback add 1 2 3")
        output, = self.run_command("/llmm fallback rm 1-2")
        self.assertIn("已移除 2 条", output)
        self.assertEqual(
            [e["model"] for e in self.store.fallback_config()["pool"]], ["m3"]
        )

    def test_move_changes_priority(self):
        self.run_command("/llmm fallback add 1 2 3")
        output, = self.run_command("/llmm fallback move 3 1")
        self.assertIn("已把第 3 条移动到第 1 位", output)
        self.assertEqual(
            [e["model"] for e in self.store.fallback_config()["pool"]],
            ["m3", "m1", "m2"],
        )

    def test_mode_max_and_cooldown(self):
        output, = self.run_command("/llmm fallback mode sticky")
        self.assertIn("已切换为 sticky", output)
        self.assertEqual(self.store.fallback_config()["mode"], "sticky")

        output, = self.run_command("/llmm fallback max 4")
        self.assertIn("尝试上限已设为 4", output)
        self.assertEqual(self.store.fallback_config()["max_attempts"], 4)

        output, = self.run_command("/llmm fallback cooldown 0")
        self.assertIn("冷却已设为 0 秒", output)
        self.assertEqual(self.store.fallback_config()["cooldown_seconds"], 0)

    def test_clear_requires_confirmation(self):
        self.run_command("/llmm fallback add 1 2")
        self.run_command("/llmm fallback on")

        output, = self.run_command("/llmm fallback clear")
        self.assertIn("确认请执行", output)
        self.assertEqual(len(self.store.fallback_config()["pool"]), 2)

        output, = self.run_command("/llmm fallback clear confirm")
        self.assertIn("已清空 2 条备选", output)
        self.assertEqual(self.store.fallback_config()["pool"], [])
        self.assertFalse(self.store.fallback_config()["enabled"])

    def test_check_reports_missing_entries(self):
        self.run_command("/llmm fallback add 1 3")
        self.store.remove_models("A_通用", ["m3"])
        output, = self.run_command("/llmm fallback check")
        self.assertIn("可解析 1 条", output)
        self.assertIn("失效 1 条", output)
        self.assertIn("实例或模型已删除", output)

    def test_fallback_test_reports_latency_per_model(self):
        self.run_command("/llmm fallback add 2 3")
        tested = []

        async def fake_test(store, item):
            tested.append(item["model"])
            if item["model"] == "m2":
                return (item, False, 0.0, "boom")
            return (item, True, 123.0, None)

        self.plugin._test_one_model = fake_test
        output, = self.run_command("/llmm fallback test")
        self.assertIn("[1] A_通用/m1（主）", output)
        self.assertIn("[2] A_通用/m2（备1）", output)
        self.assertIn("[3] A_通用/m3（备2）", output)
        self.assertIn("✅", output)
        self.assertIn("123 ms", output)
        self.assertIn("失败：boom", output)
        self.assertIn("2/3 成功", output)
        self.assertEqual(sorted(tested), ["m1", "m2", "m3"])

        output, = self.run_command("/llmm fallback latency")
        self.assertIn("2/3 成功", output)

    def test_non_admin_can_view_but_cannot_write(self):
        self.is_admin = False
        output, = self.run_command("/llmm fallback")
        self.assertIn("故障转移：关闭", output)

        output, = self.run_command("/llmm fallback add 1")
        self.assertIn("此操作仅管理员可用", output)
        self.assertEqual(self.store.fallback_config()["pool"], [])

    def test_cooldown_zero_with_sticky_warns_about_probing(self):
        output, = self.run_command("/llmm fallback cooldown 0")
        self.assertIn("冷却已设为 0 秒", output)
        self.assertIn("sticky 模式下 0 秒冷却", output)
        self.assertEqual(self.store.fallback_config()["cooldown_seconds"], 0)

    def test_store_api_self_check_detects_legacy_class(self):
        check = self.ns["_store_api_problems"]
        self.assertEqual(check(self.store), [])

        class LegacyStore:
            pass

        problems = check(LegacyStore())
        self.assertTrue(problems)
        self.assertIn("缺少方法", "；".join(problems))

    def test_unknown_action_shows_usage(self):
        output, = self.run_command("/llmm fallback wat")
        self.assertIn("用法：", output)
        self.assertIn("/llmm fallback add", output)

    def test_recover_command_probes_primary_and_clears_degrade(self):
        self.store.set_degraded("A_通用", "m2")
        self.store.mark_failure_cooldown("A_通用", "m1", "A", 120, "model")
        self.store.mark_failure_cooldown("A_通用", "m1", "A", 120, "model")

        status_out, = self.run_command("/llmm fallback")
        self.assertIn("连续失败 2 次，退避中", status_out)
        self.assertIn("/llmm f recover", status_out)

        async def fail_probe(store, item):
            return (item, False, 0.0, "HTTP 503")

        self.plugin._test_one_model = fail_probe
        out_fail, = self.run_command("/llmm fallback recover")
        self.assertIn("仍不可用", out_fail)
        self.assertIsNotNone(self.store.degraded_model())

        async def ok_probe(store, item):
            return (item, True, 88.0, None)

        self.plugin._test_one_model = ok_probe
        out_ok, = self.run_command("/llmm fallback probe")
        self.assertIn("探活正常", out_ok)
        self.assertIn("已解除全局降级", out_ok)
        self.assertIsNone(self.store.degraded_model())
        self.assertEqual(self.store.cooldown_remaining("A_通用", "m1", "A"), 0)
        self.assertEqual(self.store.fail_streak("A_通用", "m1", "A"), 0)


if __name__ == "__main__":
    unittest.main()
