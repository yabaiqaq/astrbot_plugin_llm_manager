"""store.py 的独立单元测试（不依赖 AstrBot 运行时）。

运行方式：
    python -m unittest discover -s tests -p "test_*.py"
或直接：
    python tests/test_store.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _astrbot_stub  # noqa: E402,F401  无 astrbot 环境时注入 logger 替身
from astrbot_plugin_llm_manager.store import DEFAULT_MODALITIES, Store


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "backends.json"
        self.store = Store(self.path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def seed(self) -> Store:
        s = self.store
        s.add_source("DeepSeek", "https://api.deepseek.com/v1", "sk-a")
        s.add_instance("DeepSeek", "通用", ["deepseek-chat", "deepseek-v3"])
        s.add_instance("DeepSeek", "推理", ["deepseek-reasoner"])
        s.add_source("硅基流动", "https://api.siliconflow.cn/v1", "sk-b")
        s.add_instance("硅基流动", "通用", ["Qwen/Qwen2.5-72B-Instruct"])
        return s

    # ---------- 一级：Source ----------

    def test_add_source_reuse_same_site_and_base(self):
        s = self.store
        src1 = s.add_source("DeepSeek", "https://api.deepseek.com/v1", "sk-a")
        src2 = s.add_source("DeepSeek", "https://api.deepseek.com/v1", "sk-b")
        self.assertEqual(src1["id"], src2["id"])
        self.assertEqual(len(src1["key"]), 2)  # key 合并且去重
        self.assertEqual(len(s.sources()), 1)

    def test_add_source_same_site_diff_base(self):
        s = self.store
        s.add_source("OpenAI", "https://api.openai.com/v1", "k1")
        s.add_source("OpenAI", "https://ark.cn-beijing.volces.com/api/v3", "k2")
        self.assertEqual(len(s.sources()), 2)
        self.assertEqual(s.sources()[1]["id"], "OpenAI-2")

    def test_source_config_shape(self):
        s = self.store
        src = s.add_source("DeepSeek", "https://api.deepseek.com/v1/", "sk-a")
        cfg = s.source_config(src)
        self.assertEqual(cfg["api_base"], "https://api.deepseek.com/v1")  # 去尾部斜杠
        self.assertEqual(cfg["key"], ["sk-a"])
        self.assertIn("type", cfg)
        self.assertIn("provider_type", cfg)

    # ---------- 二级：Instance ----------

    def test_instance_id_auto_and_collision(self):
        s = self.seed()
        inst = s.find_instance("DeepSeek_推理")
        self.assertIsNotNone(inst)
        # 撞名自动加后缀
        s.add_instance("DeepSeek", "推理", ["m2"])
        self.assertIsNotNone(s.find_instance("DeepSeek_推理-2"))

    def test_add_instance_unknown_site_raises(self):
        with self.assertRaises(ValueError):
            self.store.add_instance("不存在", "通用", ["m"])

    def test_remove_instance_clears_references(self):
        s = self.seed()
        s.set_default("DeepSeek_推理")
        s.set_conversation_override("umo-1", "DeepSeek_推理")
        self.assertTrue(s.remove_instance("DeepSeek_推理"))
        self.assertEqual(s.data["default_instance"], "")
        self.assertEqual(s.data["default_model"], "")
        self.assertNotIn("umo-1", s.data["overrides"])

    # ---------- 三级：Model ----------

    def test_add_models_dedup(self):
        s = self.seed()
        n = s.add_models("DeepSeek_通用", ["deepseek-chat", "deepseek-r1"])
        self.assertEqual(n, 1)  # deepseek-chat 已存在
        inst = s.find_instance("DeepSeek_通用")
        self.assertEqual(len(inst["models"]), 3)

    def test_remove_models(self):
        s = self.seed()
        n = s.remove_models("DeepSeek_通用", ["deepseek-chat"])
        self.assertEqual(n, 1)

    # ---------- 目录与编号 ----------

    def test_catalog_numbering(self):
        s = self.seed()
        cat = s.build_catalog()
        self.assertEqual([i["num"] for i in cat], [1, 2, 3, 4])
        self.assertEqual(cat[0]["model"], "deepseek-chat")
        self.assertEqual(cat[3]["model"], "Qwen/Qwen2.5-72B-Instruct")

    def test_find_in_catalog_by_num_model_instance(self):
        s = self.seed()
        self.assertEqual(s.find_in_catalog("3")["model"], "deepseek-reasoner")
        self.assertEqual(s.find_in_catalog("deepseek-v3")["num"], 2)
        self.assertEqual(s.find_in_catalog("DeepSeek_推理")["instance_id"], "DeepSeek_推理")

    def test_find_in_catalog_by_full_path(self):
        s = self.seed()
        item = s.find_in_catalog("DeepSeek_通用/deepseek-v3")
        self.assertIsNotNone(item)
        self.assertEqual(item["num"], 2)
        self.assertEqual(item["model"], "deepseek-v3")
        self.assertEqual(item["instance_id"], "DeepSeek_通用")
        # 不存在的路径
        self.assertIsNone(s.find_in_catalog("DeepSeek_通用/nonexistent"))
        self.assertIsNone(s.find_in_catalog("Nonexistent_组/deepseek-chat"))

    def test_search_models_case_insensitive_and_partial(self):
        s = self.seed()
        items = s.search_models("  DEEPSEEK  ")
        self.assertEqual([item["num"] for item in items], [1, 2, 3])
        self.assertEqual(s.search_models("seek-v")[0]["model"], "deepseek-v3")

    def test_search_models_multiple_keywords_and_slash(self):
        s = self.seed()
        items = s.search_models("72B   qWEN")
        self.assertEqual([item["num"] for item in items], [4])
        self.assertEqual(s.search_models("Qwen/Qwen2.5")[0]["num"], 4)
        self.assertEqual(s.search_models("deepseek 72b"), [])

    def test_search_models_preserves_duplicate_names_and_disabled(self):
        s = self.seed()
        s.add_models("硅基流动_通用", ["deepseek-v3"])
        s.set_instance_enabled("DeepSeek_通用", False)
        items = s.search_models("deepseek-v3")
        self.assertEqual([item["num"] for item in items], [2, 5])
        self.assertEqual([item["disabled"] for item in items], [True, False])
        self.assertEqual(
            [s.find_in_catalog(str(item["num"])) for item in items], items
        )
        s.find_source("硅基流动")["enabled"] = False
        self.assertTrue(all(item["disabled"] for item in s.search_models("deepseek-v3")))

    def test_search_models_matches_source_instance_site_and_api_base(self):
        s = self.seed()
        # 站名 / 源 ID
        self.assertEqual([item["num"] for item in s.search_models("硅基流动")], [4])
        # 接口地址
        self.assertEqual([item["num"] for item in s.search_models("api.deepseek.com")], [1, 2, 3])
        self.assertEqual([item["num"] for item in s.search_models("SILICONFLOW.CN")], [4])
        # 实例 ID
        self.assertEqual([item["num"] for item in s.search_models("通用")], [1, 2, 4])
        self.assertEqual([item["num"] for item in s.search_models("deepseek_推理")], [3])
        # 跨字段多关键词组合
        self.assertEqual([item["num"] for item in s.search_models("硅基流动 qwen")], [4])
        self.assertEqual([item["num"] for item in s.search_models("api.deepseek.com 推理")], [3])
        self.assertEqual(s.search_models("硅基流动 reasoner"), [])
        # 不匹配密钥与适配器类型
        self.assertEqual(s.search_models("sk-a"), [])
        self.assertEqual(s.search_models("openai_chat_completion"), [])

    def test_search_models_matches_imported_provider_source_id(self):
        self.store.import_from_astrbot_config({
            "provider_sources": [
                {
                    "id": "String-GLM",
                    "provider": "openai",
                    "type": "openai_chat_completion",
                    "api_base": "https://ai.qpcmqam.cn/v1",
                    "key": ["sk-secret-1"],
                    "enable": True,
                },
                {
                    "id": "魔搭",
                    "provider": "modelscope",
                    "type": "openai_chat_completion",
                    "api_base": "https://api-inference.modelscope.cn/v1",
                    "key": ["sk-secret-2"],
                    "enable": True,
                },
            ],
            "provider": [
                {"id": "p1", "provider_source_id": "String-GLM", "model": "glm-5.3-flash", "enable": True},
                {"id": "p2", "provider_source_id": "魔搭", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "enable": True},
                {"id": "p3", "provider_source_id": "魔搭", "model": "Qwen/Qwen3.8-Flash-Next", "enable": True},
            ],
        })
        self.assertEqual([i["model"] for i in self.store.search_models("string-glm")], ["glm-5.3-flash"])
        self.assertEqual(
            [i["model"] for i in self.store.search_models("魔搭 deepseek")],
            ["deepseek-ai/DeepSeek-V4.1-Flash-1017"],
        )
        self.assertEqual([i["model"] for i in self.store.search_models("qpcmqam")], ["glm-5.3-flash"])
        self.assertEqual(self.store.search_models("sk-secret-1"), [])

    def test_search_models_tolerates_hyphens_and_underscores(self):
        self.store.add_source("Zhenhe", "https://zh.example/v1", "sk-1")
        self.store.add_instance("Zhenhe", "gemini", ["gemini-3.8-flash", "gpt-4o-mini"])
        # 省略或替换 - / _ 仍可一次命中
        self.assertEqual([i["model"] for i in self.store.search_models("gemini3.8")], ["gemini-3.8-flash"])
        self.assertEqual([i["model"] for i in self.store.search_models("gemini_3.8")], ["gemini-3.8-flash"])
        self.assertEqual([i["model"] for i in self.store.search_models("gpt4o")], ["gpt-4o-mini"])
        self.assertEqual([i["model"] for i in self.store.search_models("zhenhegemini")], ["gemini-3.8-flash", "gpt-4o-mini"])
        # 保留小数点，避免 38 误匹配 3.8
        self.assertEqual(self.store.search_models("gemini38"), [])

    def test_search_models_empty_and_no_match(self):
        self.assertEqual(self.store.search_models("deepseek"), [])
        s = self.seed()
        self.assertEqual(s.search_models("  \t  "), [])
        self.assertEqual(s.search_models("nonexistent-model"), [])

    # ---------- 路由 ----------

    def test_resolve_req_model(self):
        s = self.seed()
        r = s.resolve(req_model="deepseek-reasoner")
        self.assertEqual(r["model_name"], "deepseek-reasoner")
        self.assertEqual(r["instance"]["id"], "DeepSeek_推理")

    def test_resolve_conversation_override(self):
        s = self.seed()
        s.set_conversation_override("umo-A", "硅基流动_通用")
        r = s.resolve(umo="umo-A")
        self.assertEqual(r["instance"]["id"], "硅基流动_通用")

    def test_conversation_override_keeps_selected_model(self):
        s = self.seed()
        # deepseek-v3 是 DeepSeek_通用 的第二个模型，不能被首个模型覆盖
        s.set_conversation_override("umo-A", "deepseek-v3")
        r = s.resolve(umo="umo-A")
        self.assertEqual(r["instance"]["id"], "DeepSeek_通用")
        self.assertEqual(r["model_name"], "deepseek-v3")

    def test_conversation_override_legacy_string(self):
        s = self.seed()
        s.data["overrides"]["umo-legacy"] = "DeepSeek_推理"
        r = s.resolve(umo="umo-legacy")
        self.assertEqual(r["instance"]["id"], "DeepSeek_推理")
        self.assertEqual(r["model_name"], "deepseek-reasoner")

    def test_refresh_if_changed_sees_other_instance_writes(self):
        """两个 Store 实例（热重载/懒加载）之间应能互相看到落盘变更。"""
        s = self.seed()
        other = Store(self.path)
        other.set_conversation_override(
            "Tsumugi:GroupMessage:1121853964", "deepseek-v3"
        )

        # 旧实例尚未刷新前看不到
        self.assertIsNone(s.get_conversation_override("Tsumugi:GroupMessage:1121853964"))
        self.assertTrue(s.refresh_if_changed())
        override = s.get_conversation_override("Tsumugi:GroupMessage:1121853964")
        self.assertEqual(override["model"], "deepseek-v3")

        # 指令侧清除后，路由侧刷新也应立即失效
        self.assertTrue(s.clear_conversation_override("Tsumugi:GroupMessage:1121853964"))
        self.assertTrue(other.refresh_if_changed())
        self.assertIsNone(
            other.get_conversation_override("Tsumugi:GroupMessage:1121853964")
        )
        # 没有新变更时不必重复重载
        self.assertFalse(other.refresh_if_changed())

    def test_override_keys_match_short_session_id(self):
        """完整 umo 与短 session_id 应指向同一会话切换。"""
        s = self.seed()
        full = "Tsumugi:GroupMessage:1121853964"
        s.set_conversation_override(full, "deepseek-v3")

        override = s.get_conversation_override("1121853964")
        self.assertEqual(override["model"], "deepseek-v3")
        self.assertEqual(s.resolve(umo="1121853964")["model_name"], "deepseek-v3")

        self.assertTrue(s.clear_conversation_override("1121853964"))
        self.assertIsNone(s.get_conversation_override(full))

    def test_set_override_migrates_equivalent_key(self):
        """用另一种 umo 写法重新设置时，旧键应合并掉。"""
        s = self.seed()
        s.data["overrides"]["1121853964"] = {
            "instance_id": "DeepSeek_通用",
            "model": "deepseek-v3",
        }
        s.set_conversation_override(
            "Tsumugi:GroupMessage:1121853964", "deepseek-chat"
        )
        self.assertNotIn("1121853964", s.data["overrides"])
        override = s.get_conversation_override(
            "Tsumugi:GroupMessage:1121853964"
        )
        self.assertEqual(override["model"], "deepseek-chat")

    def test_ambiguous_suffix_does_not_merge_other_sessions(self):
        """短 id 同时匹配多个平台会话时，不擅自合并或清除。"""
        s = self.seed()
        s.data["overrides"]["BotA:GroupMessage:42"] = {
            "instance_id": "DeepSeek_通用",
            "model": "deepseek-v3",
        }
        s.data["overrides"]["BotB:GroupMessage:42"] = {
            "instance_id": "DeepSeek_推理",
            "model": "deepseek-reasoner",
        }
        s.set_conversation_override("42", "deepseek-chat")
        self.assertIn("BotA:GroupMessage:42", s.data["overrides"])
        self.assertIn("BotB:GroupMessage:42", s.data["overrides"])
        # 精确命中时只删自己，不影响两个完整 umo 的会话
        self.assertTrue(s.clear_conversation_override("42"))
        self.assertNotIn("42", s.data["overrides"])
        self.assertEqual(
            s.get_conversation_override("BotA:GroupMessage:42")["model"],
            "deepseek-v3",
        )

    def test_remove_default_model_clears_pointer(self):
        s = self.seed()
        s.set_default("deepseek-v3")
        self.assertEqual(s.remove_models("DeepSeek_通用", ["deepseek-v3"]), 1)
        self.assertEqual(s.data["default_model"], "")
        # 仍能回退到同实例第一个可用模型
        self.assertEqual(s.resolve()["instance"]["id"], "DeepSeek_通用")

    def test_resolve_default_then_fallback(self):
        s = self.seed()
        r = s.resolve()
        self.assertEqual(r["instance"]["id"], "DeepSeek_通用")  # 第一个可用实例
        s.set_default("DeepSeek_推理")
        r = s.resolve()
        self.assertEqual(r["model_name"], "deepseek-reasoner")

    def test_resolve_respects_disabled(self):
        s = self.seed()
        s.set_instance_enabled("DeepSeek_通用", False)
        r = s.resolve()
        self.assertEqual(r["instance"]["id"], "DeepSeek_推理")

    def test_resolve_empty_returns_none(self):
        r = Store(self.path).resolve()
        self.assertIsNone(r)

    def test_persistence(self):
        s = self.seed()
        s.set_default("DeepSeek_推理")
        s2 = Store(self.path)  # 重新读取
        self.assertEqual(s2.data["default_instance"], "DeepSeek_推理")
        self.assertEqual(len(s2.sources()), 2)

    def test_load_partial_config_merges_defaults(self):
        self.path.write_text('{"version": 1}', encoding="utf-8")
        s = Store(self.path)
        self.assertEqual(s.sources(), [])
        self.assertEqual(s.build_catalog(), [])
        self.assertIsNone(s.resolve())
        s.add_source("A", "https://a.example/v1", "k")  # 不应因缺字段崩溃

    def test_load_corrupt_config_backs_up(self):
        self.path.write_text("{not json", encoding="utf-8")
        s = Store(self.path)
        self.assertEqual(s.sources(), [])
        backups = list(self.path.parent.glob("backends.json.corrupt-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "{not json")

    def test_unreadable_config_is_not_overwritten(self):
        self.path.mkdir()  # 让 read_text 抛 OSError（IsADirectoryError）

        s = Store(self.path)
        self.assertEqual(s.build_catalog(), [])
        s.add_source("A", "https://a.example/v1", "k")  # save 应被拒绝
        self.assertTrue(self.path.is_dir(), "读取失败时不能覆盖磁盘现场")

    def test_import_reads_agent_runner_default(self):
        s = Store(self.path)
        config = {
            "provider_sources": [
                {
                    "id": "deepseek", "provider": "deepseek",
                    "type": "openai_chat_completion", "provider_type": "chat_completion",
                    "key": ["sk-a"], "api_base": "https://api.deepseek.com/v1",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
            ],
            "provider": [
                {"id": "deepseek/m1", "enable": True, "provider_source_id": "deepseek",
                 "model": "m1", "modalities": ["text"]},
            ],
            "agent_runner": {
                "config": {"model": {"provider_id": "deepseek/m1"}},
            },
        }
        result = s.import_from_astrbot_config(config)
        self.assertTrue(result["auto_default_set"])
        self.assertEqual(s.data["default_model"], "m1")
        self.assertEqual(s.data["default_instance"], "deepseek")

    def test_modalities_default(self):
        s = self.seed()
        item = s.find_in_catalog("deepseek-chat")
        self.assertEqual(item["modalities"], DEFAULT_MODALITIES)

    # ---------- 从 AstrBot 配置导入 ----------

    def test_import_from_astrbot_config(self):
        s = Store(self.path)
        config = {
            "provider_sources": [
                {
                    "id": "deepseek",
                    "provider": "deepseek",
                    "type": "openai_chat_completion",
                    "provider_type": "chat_completion",
                    "key": ["sk-test"],
                    "api_base": "https://api.deepseek.com/v1/",
                    "timeout": 120,
                    "proxy": "",
                    "custom_headers": {},
                    "enable": True,
                },
                {
                    "id": "openai_1",
                    "provider": "openai",
                    "type": "openai_chat_completion",
                    "provider_type": "chat_completion",
                    "key": ["sk-other"],
                    "api_base": "https://api.apilio.cn/v1",
                    "timeout": 120,
                    "proxy": "",
                    "custom_headers": {},
                    "enable": True,
                },
            ],
            "provider": [
                {
                    "id": "deepseek/deepseek-v4-flash",
                    "enable": True,
                    "provider_source_id": "deepseek",
                    "model": "deepseek-v4-flash",
                    "modalities": ["text", "tool_use"],
                },
                {
                    "id": "deepseek/deepseek-v4-pro",
                    "enable": True,
                    "provider_source_id": "deepseek",
                    "model": "deepseek-v4-pro",
                    "modalities": ["text", "tool_use"],
                },
                {
                    "id": "openai_1/gpt-5.5",
                    "enable": True,
                    "provider_source_id": "openai_1",
                    "model": "gpt-5.5",
                    "modalities": ["text", "tool_use", "image"],
                },
                {
                    # dashscope agent_runner，没有 provider_source_id，应跳过
                    "id": "dashscope",
                    "type": "dashscope",
                    "provider_type": "agent_runner",
                    "enable": True,
                },
            ],
        }
        result = s.import_from_astrbot_config(config)
        self.assertEqual(result["imported_sources"], 2)
        self.assertEqual(result["imported_instances"], 2)
        self.assertEqual(result["imported_models"], 3)
        self.assertEqual(result["skipped"], ["dashscope"])
        self.assertEqual(result["total_sources"], 2)
        self.assertEqual(result["total_models"], 3)

        # 验证三级结构
        cat = s.build_catalog()
        self.assertEqual([i["model"] for i in cat], [
            "gpt-5.5", "deepseek-v4-flash", "deepseek-v4-pro"
        ])
        # 目录按 api_base 排序，实例 id 就是提供商源唯一 ID
        self.assertEqual(cat[0]["instance_id"], "openai_1")
        self.assertEqual(cat[1]["instance_id"], "deepseek")
        # api_base 去尾部斜杠
        src = s.find_source("deepseek")
        self.assertEqual(src["api_base"], "https://api.deepseek.com/v1")
        # modalities 保留
        self.assertEqual(cat[0]["modalities"], ["text", "tool_use", "image"])

    def test_import_idempotent(self):
        s = Store(self.path)
        config = {
            "provider_sources": [
                {
                    "id": "deepseek", "provider": "deepseek",
                    "type": "openai_chat_completion", "provider_type": "chat_completion",
                    "key": ["sk-test"], "api_base": "https://api.deepseek.com/v1",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
            ],
            "provider": [
                {"id": "deepseek/m1", "enable": True, "provider_source_id": "deepseek",
                 "model": "m1", "modalities": ["text"]},
            ],
        }
        r1 = s.import_from_astrbot_config(config)
        r2 = s.import_from_astrbot_config(config)
        self.assertEqual(r1["imported_sources"], 1)
        self.assertEqual(r1["imported_models"], 1)
        # 第二次导入不应重复创建
        self.assertEqual(r2["imported_sources"], 0)
        self.assertEqual(r2["imported_instances"], 0)
        self.assertEqual(r2["imported_models"], 0)
        self.assertEqual(r2["total_models"], 1)

    def test_import_preserves_original_default(self):
        """导入时自动读取原 default_provider_id 并设为全局默认。"""
        s = Store(self.path)
        config = {
            "provider_sources": [
                {
                    "id": "deepseek", "provider": "deepseek",
                    "type": "openai_chat_completion", "provider_type": "chat_completion",
                    "key": ["sk-a"], "api_base": "https://api.deepseek.com/v1",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
                {
                    "id": "gemini", "provider": "gemini",
                    "type": "openai_chat_completion", "provider_type": "chat_completion",
                    "key": ["sk-b"], "api_base": "https://generativelanguage.googleapis.com/v1beta",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
            ],
            "provider": [
                {"id": "deepseek/m1", "enable": True, "provider_source_id": "deepseek",
                 "model": "m1", "modalities": ["text"]},
                {"id": "gemini/gemini-2.5-pro", "enable": True, "provider_source_id": "gemini",
                 "model": "gemini-2.5-pro", "modalities": ["text"]},
            ],
            "provider_settings": {
                "default_provider_id": "gemini/gemini-2.5-pro",
            },
        }
        result = s.import_from_astrbot_config(config)
        self.assertTrue(result["auto_default_set"])
        self.assertEqual(result["original_default"], "gemini/gemini-2.5-pro")
        self.assertEqual(s.data["default_instance"], "gemini")
        self.assertEqual(s.data["default_model"], "gemini-2.5-pro")
        # resolve 应返回 gemini 而不是兜底的 deepseek
        routed = s.resolve()
        self.assertEqual(routed["model_name"], "gemini-2.5-pro")

    def test_import_does_not_override_existing_default(self):
        """如果用户已设全局默认，导入时不覆盖。"""
        s = Store(self.path)
        config = {
            "provider_sources": [
                {
                    "id": "deepseek", "provider": "deepseek",
                    "type": "openai_chat_completion", "provider_type": "chat_completion",
                    "key": ["sk-a"], "api_base": "https://api.deepseek.com/v1",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
            ],
            "provider": [
                {"id": "deepseek/m1", "enable": True, "provider_source_id": "deepseek",
                 "model": "m1", "modalities": ["text"]},
            ],
            "provider_settings": {
                "default_provider_id": "deepseek/m1",
            },
        }
        # 先手动设一个默认
        s.add_source("Other", "https://other.com/v1", "sk-other")
        s.add_instance("Other", "默认", ["other-model"])
        s.set_default("other-model")
        self.assertEqual(s.data["default_model"], "other-model")

        result = s.import_from_astrbot_config(config)
        self.assertFalse(result["auto_default_set"])
        # 原有默认不被覆盖
        self.assertEqual(s.data["default_model"], "other-model")

    def test_import_skips_llm_manager_self_as_default(self):
        """如果原 default_provider_id 指向 llm_manager 自身，不自动设置。"""
        s = Store(self.path)
        config = {
            "provider_sources": [
                {
                    "id": "llm_manager", "provider": "llm_manager",
                    "type": "llm_manager", "provider_type": "chat_completion",
                    "key": [], "api_base": "",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
                {
                    "id": "deepseek", "provider": "deepseek",
                    "type": "openai_chat_completion", "provider_type": "chat_completion",
                    "key": ["sk-a"], "api_base": "https://api.deepseek.com/v1",
                    "timeout": 120, "proxy": "", "custom_headers": {}, "enable": True,
                },
            ],
            "provider": [
                {"id": "llm_manager/main", "enable": True, "provider_source_id": "llm_manager",
                 "model": "main", "modalities": ["text"]},
                {"id": "deepseek/m1", "enable": True, "provider_source_id": "deepseek",
                 "model": "m1", "modalities": ["text"]},
            ],
            "provider_settings": {
                "default_provider_id": "llm_manager/main",
            },
        }
        result = s.import_from_astrbot_config(config)
        self.assertFalse(result["auto_default_set"])
        self.assertEqual(s.data.get("default_instance", ""), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
