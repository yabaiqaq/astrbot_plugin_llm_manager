"""验证故障转移回执图片：内容以最终模型为主、尺寸正确、不泄露密钥。"""
from __future__ import annotations

import sys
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


if __name__ == "__main__":
    unittest.main()