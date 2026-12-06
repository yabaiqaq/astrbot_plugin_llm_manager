"""验证故障转移回执图片：内容以最终模型为主、尺寸正确、不泄露密钥。"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw

import _astrbot_stub  # noqa: E402,F401  无 astrbot 环境时注入 logger 替身
from astrbot_plugin_llm_manager import renderer  # noqa: E402

DEGRADE = {
    "kind": "degrade",
    "title": "已自动降级",
    "subtitle": "主模型不可用，本次请求已由备用模型处理",
    "accent": "#F08C2E",
    "accent2": "#F7B267",
    "rows": [
        {"label": "当前使用", "value": "书生/deepseek-v4.1-flash-1017",
         "note": "已自动切换", "tone": "ok"},
        {"label": "主模型", "value": "Zhehe-gemini/gem-3.8-flash",
         "note": "HTTP 429", "tone": "warn"},
        {"label": "已跳过", "value": "魔搭/deepseek-ai/DeepSeek-V4.1-Flash-1017"
                                     "（鉴权或额度异常）", "note": "1 个",
         "tone": "muted"},
    ],
    "text": "主模型 Zhehe-gemini/gem-3.8-flash 请求失败（HTTP 429），"
            "已自动降级为 书生/deepseek-v4.1-flash-1017",
}


class NoticeRendererTest(unittest.TestCase):
    def test_degrade_card_focuses_final_model(self):
        if not renderer.notice_font_available():
            self.skipTest("当前环境没有中文字体")
        texts: list[str] = []
        original = ImageDraw.ImageDraw.text

        def record(draw, xy, text, *args, **kwargs):
            texts.append(text)
            return original(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", record):
            path = Path(renderer.render_notice_image(DEGRADE))
        try:
            with Image.open(path) as image:
                self.assertEqual(image.width, renderer.NOTICE_WIDTH)
                self.assertGreater(image.height, 200)
                image.verify()
            joined = "\n".join(texts)
            self.assertIn("已自动降级", joined)
            self.assertIn("书生/deepseek-v4.1-flash-1017", joined)
            self.assertIn("魔搭/deepseek-ai/DeepSeek-V4.1-Flash-1017", joined)
            self.assertIn("HTTP 429", joined)
            self.assertNotIn("secret", joined.lower())
        finally:
            path.unlink()

    def test_long_values_wrap_inside_card(self):
        if not renderer.notice_font_available():
            self.skipTest("当前环境没有中文字体")
        payload = dict(DEGRADE)
        payload["rows"] = [
            {"label": "当前使用",
             "value": "超长实例名_" * 12 + "model-name-" + "x" * 80,
             "note": "已自动切换", "tone": "ok"},
        ]
        path = Path(renderer.render_notice_image(payload))
        try:
            with Image.open(path) as image:
                self.assertEqual(image.width, renderer.NOTICE_WIDTH)
                # 多行换行必然让卡片高于单行版本
                self.assertGreater(image.height, 230)
                image.verify()
        finally:
            path.unlink()

    def test_missing_cjk_font_raises_for_text_fallback(self):
        with patch.object(renderer, "notice_font_available", return_value=False):
            with self.assertRaises(RuntimeError):
                renderer.render_notice_image({"rows": []})


class CjkFontDiscoveryTest(unittest.TestCase):
    def setUp(self):
        renderer.reset_font_cache()
        renderer.set_extra_font_dirs([])

    def tearDown(self):
        renderer.set_extra_font_dirs([])
        renderer.reset_font_cache()

    def test_font_priority_prefers_source_han_sans_sc_regular(self):
        candidates = [
            "/usr/share/fonts/DejaVuSans.ttf",
            "/usr/share/fonts/SourceHanSerifSC-Regular.otf",
            "/usr/share/fonts/SourceHanSansSC-Bold.otf",
            "/usr/share/fonts/SourceHanSansSC-Light.otf",
            "/usr/share/fonts/SourceHanSansJP-Regular.otf",
            "/usr/share/fonts/SourceHanSansSC-Regular.otf",
        ]
        ordered = sorted(candidates, key=renderer._font_priority)
        self.assertEqual(ordered[0], "/usr/share/fonts/SourceHanSansSC-Regular.otf")
        self.assertLess(
            ordered.index("/usr/share/fonts/SourceHanSansSC-Bold.otf"),
            ordered.index("/usr/share/fonts/SourceHanSerifSC-Regular.otf"),
        )
        self.assertLess(
            ordered.index("/usr/share/fonts/SourceHanSerifSC-Regular.otf"),
            ordered.index("/usr/share/fonts/DejaVuSans.ttf"),
        )

    def test_font_supports_cjk_distinguishes_latin_and_cjk(self):
        latin = Path("C:/Windows/Fonts/arial.ttf")
        cjk = Path("C:/Windows/Fonts/msyh.ttc")
        if not (latin.is_file() and cjk.is_file()):
            self.skipTest("需要 Windows 示例字体 arial.ttf 与 msyh.ttc")
        self.assertFalse(renderer._font_supports_cjk(str(latin)))
        self.assertTrue(renderer._font_supports_cjk(str(cjk)))

    def test_resolve_falls_back_to_fc_list_and_directory_scan(self):
        real_cjk = renderer.resolve_cjk_font()
        if real_cjk is None:
            self.skipTest("当前环境没有可用的真实中文字体")
        real_path = Path(real_cjk[0])

        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "custom" / "source-han"
            nested.mkdir(parents=True)
            copied = nested / f"SourceHanSansSC-Regular{real_path.suffix}"
            shutil.copy2(real_path, copied)

            # 1. 固定路径不存在时，应通过 fc-list 发现任意路径的思源黑体
            renderer.reset_font_cache()
            with (
                patch.object(renderer, "_CJK_FONT_CANDIDATES", []),
                patch.object(renderer, "_DEFAULT_FONT_SEARCH_DIRS", []),
                patch.object(renderer, "_fc_list_cjk_fonts", return_value=[str(copied)]),
            ):
                hit = renderer.resolve_cjk_font()
                self.assertIsNotNone(hit)
                self.assertEqual(Path(hit[0]), copied)

            # 2. 无 fontconfig 时，应递归扫描目录并发现子目录里的思源黑体
            renderer.reset_font_cache()
            with (
                patch.object(renderer, "_CJK_FONT_CANDIDATES", []),
                patch.object(renderer, "_fc_list_cjk_fonts", return_value=[]),
                patch.object(renderer, "_DEFAULT_FONT_SEARCH_DIRS", [tmp]),
            ):
                hit = renderer.resolve_cjk_font()
                self.assertIsNotNone(hit)
                self.assertEqual(Path(hit[0]), copied)

            # 3. 额外字体目录（如 data_dir/fonts）优先级最高
            renderer.set_extra_font_dirs([tmp])
            with (
                patch.object(renderer, "_CJK_FONT_CANDIDATES", []),
                patch.object(renderer, "_fc_list_cjk_fonts", return_value=[]),
                patch.object(renderer, "_DEFAULT_FONT_SEARCH_DIRS", []),
            ):
                hit = renderer.resolve_cjk_font()
                self.assertIsNotNone(hit)
                self.assertEqual(Path(hit[0]), copied)


if __name__ == "__main__":
    unittest.main()