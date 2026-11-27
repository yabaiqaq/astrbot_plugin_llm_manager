"""验证热重载后能识别并自动重建旧的 Provider 实例。"""
from __future__ import annotations

import ast
import asyncio
import sys
import types
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _astrbot_stub  # noqa: E402,F401

SOURCE = Path(__file__).resolve().parents[1] / "main.py"


def load_methods(namespace):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    plugin_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LLMManagerPlugin"
    )
    wanted = {"_rebuild_stale_provider", "_reload_provider_instance"}
    funcs = [
        node
        for node in plugin_cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in wanted
    ]
    module = ast.Module(body=funcs, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


class FakeProvider:
    def __init__(self, cfg, module, version):
        self.provider_config = dict(cfg)
        self._impl_module = module
        self._impl_version = version


class FakeManager:
    def __init__(self, insts):
        self.provider_insts = list(insts)
        self.reloaded: list[dict] = []
        self.fail = False

    async def reload(self, cfg):
        if self.fail:
            raise RuntimeError("boom")
        self.reloaded.append(dict(cfg))


class ProviderReloadTest(unittest.TestCase):
    def setUp(self):
        self.current_module = types.ModuleType("current_manager_provider")
        self.namespace = {
            "asyncio": asyncio,
            "logger": SimpleNamespace(
                info=lambda *a, **k: None,
                error=lambda *a, **k: None,
                warning=lambda *a, **k: None,
            ),
            "PROVIDER_TYPE_NAME": "llm_manager",
            "PROVIDER_IMPL_VERSION": 4,
            "_manager_provider": self.current_module,
        }
        load_methods(self.namespace)
        self.rebuild = self.namespace["_rebuild_stale_provider"]
        self.reload_instance = self.namespace["_reload_provider_instance"]

    def make_plugin(self, manager):
        plugin = SimpleNamespace(context=SimpleNamespace(provider_manager=manager))
        plugin._rebuild_stale_provider = MethodType(self.rebuild, plugin)
        plugin._reload_provider_instance = MethodType(self.reload_instance, plugin)
        return plugin

    def run_rebuild(self, plugin):
        async def runner():
            plugin._rebuild_stale_provider()
            await asyncio.sleep(0)

        asyncio.run(runner())

    def test_cold_start_does_nothing(self):
        manager = FakeManager([])
        self.run_rebuild(self.make_plugin(manager))
        self.assertEqual(manager.reloaded, [])

    def test_current_instance_is_kept(self):
        manager = FakeManager([
            FakeProvider({"type": "llm_manager", "id": "llm"}, self.current_module, 4)
        ])
        self.run_rebuild(self.make_plugin(manager))
        self.assertEqual(manager.reloaded, [])

    def test_stale_module_triggers_reload(self):
        old_module = types.ModuleType("old_manager_provider")
        manager = FakeManager([
            FakeProvider({"type": "llm_manager", "id": "llm"}, old_module, 3)
        ])
        self.run_rebuild(self.make_plugin(manager))
        self.assertEqual(manager.reloaded, [{"type": "llm_manager", "id": "llm"}])

    def test_stale_version_triggers_reload(self):
        manager = FakeManager([
            FakeProvider({"type": "llm_manager", "id": "llm"}, self.current_module, 2)
        ])
        self.run_rebuild(self.make_plugin(manager))
        self.assertEqual(len(manager.reloaded), 1)

    def test_other_provider_types_ignored(self):
        manager = FakeManager([
            FakeProvider({"type": "openai_chat_completion", "id": "x"}, None, None)
        ])
        self.run_rebuild(self.make_plugin(manager))
        self.assertEqual(manager.reloaded, [])

    def test_reload_failure_is_swallowed(self):
        manager = FakeManager([
            FakeProvider({"type": "llm_manager", "id": "llm"}, None, None)
        ])
        manager.fail = True
        self.run_rebuild(self.make_plugin(manager))
        self.assertEqual(manager.reloaded, [])

    def test_missing_manager_is_safe(self):
        plugin = SimpleNamespace(context=SimpleNamespace(provider_manager=None))
        plugin._rebuild_stale_provider = MethodType(self.rebuild, plugin)
        plugin._reload_provider_instance = MethodType(self.reload_instance, plugin)
        self.run_rebuild(plugin)


if __name__ == "__main__":
    unittest.main()