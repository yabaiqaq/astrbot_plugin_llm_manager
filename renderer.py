"""三级模型列表的卡片式图片渲染器（Pillow，零额外依赖）。

渲染结构（从上到下）：
  标题栏：LLM 供应商管理 + 统计
  当前使用中横幅（醒目绿色）
  API Base 卡片（一级）：base_url + 源数量
    源小标题（二级）：site + 类型
      实例（三级）：实例 ID + 状态标签
        模型（四级）：[序号] 模型名 + 能力标签

存储层每个 provider_source 独立（保留各自 key），显示层按 api_base 合并。
序号分配与显示顺序均按 api_base 字母排序，保持一致。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# ---------- 布局参数 ----------
WIDTH = 720
PADDING = 16
CARD_RADIUS = 14
TITLE_HEIGHT = 68
CURRENT_BANNER_H = 56
API_BASE_HEADER_H = 46
SOURCE_SUBHEADER_H = 32
INSTANCE_ROW_H = 34
MODEL_ROW_H = 34
CARD_GAP = 14
FOOTER_H = 24

# ---------- 配色 ----------
BG = "#F0F2F5"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#E4E7ED"
TITLE_BG_TOP = "#5B7FFF"
TITLE_BG_BOTTOM = "#7B5BFF"
TEXT_PRIMARY = "#1A1B1C"
TEXT_SECONDARY = "#6B7280"
TEXT_MUTED = "#9CA3AF"
ACCENT = "#5B8FF9"
ACCENT_LIGHT = "#E8F1FF"
HIGHLIGHT_BG = "#F0F7FF"
DISABLED_BG = "#F5F5F5"
DISABLED_TEXT = "#9CA3AF"
BADGE_BG = "#5B8FF9"
BADGE_TEXT = "#FFFFFF"
TAG_BG = "#F0F2F5"
TAG_TEXT = "#6B7280"
SUCCESS = "#52C41A"
WARNING = "#FAAD14"

# ---------- 字体 ----------
_FONT_EXTS = (".otf", ".ttf", ".ttc")
_CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
]
_FALLBACK_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_CANDIDATES = [
    *_CJK_FONT_CANDIDATES,
    *_FALLBACK_FONT_CANDIDATES,
]
_DEFAULT_FONT_SEARCH_DIRS = [
    str(Path(__file__).resolve().parent / "fonts"),
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.local/share/fonts"),
    os.path.expanduser("~/.fonts"),
    "/System/Library/Fonts",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
]

_extra_font_dirs: list[str] = []
_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_font_cache_is_cjk = False
_resolved_cjk_font: tuple[str, int] | None = None
_cjk_miss_at: float | None = None
_MISS_RETRY_SECONDS = 30.0
_MAX_SCAN_FONTS = 500

_SANS_CJK_HINTS = (
    "sourcehansans", "notosanscjk", "notosanssc", "pingfang", "msyh",
    "microsoftyahei", "misans", "harmonyos", "alibaba", "思源黑体", "黑体",
)
_SERIF_CJK_HINTS = (
    "serif", "song", "simsun", "ming", "kai", "fangsong", "思源宋体", "宋体",
)
_OTHER_CJK_HINTS = (
    "wqy", "microhei", "zenhei", "sarasa", "lxgw", "simhei",
    "droidsansfallback", "heiti", "yahei", "gothic", "sourcehan", "noto",
    "cjk", "han",
)


def set_extra_font_dirs(dirs: list[str | os.PathLike[str]]) -> None:
    """设置优先扫描的额外字体目录（例如插件持久化数据目录 fonts/）。"""
    global _extra_font_dirs
    _extra_font_dirs = [str(d) for d in dirs if d]
    reset_font_cache()


def reset_font_cache() -> None:
    """清空字体探测缓存。"""
    global _font_cache_is_cjk, _resolved_cjk_font, _cjk_miss_at
    _font_cache.clear()
    _font_cache_is_cjk = False
    _resolved_cjk_font = None
    _cjk_miss_at = None


def _font_priority(path: str) -> tuple[int, int, int, str]:
    """为候选字体排序（值越小越优先）：优先简体无衬线常规体。"""
    name = os.path.basename(path).lower()
    compact = re.sub(r"[\s_\-]+", "", name)
    tokens = set(re.split(r"[^a-z0-9\u4e00-\u9fff]+", name))

    if any(hint in compact or hint in name for hint in _SANS_CJK_HINTS):
        family = 0
    elif any(hint in compact or hint in name for hint in _SERIF_CJK_HINTS):
        family = 3
    elif any(hint in compact or hint in name for hint in _OTHER_CJK_HINTS):
        family = 1
    elif tokens & {"zh", "cn", "sc", "hans", "chinese"} or any(
        hint in path.lower() for hint in ("cjk", "chinese", "zh", "sourcehan")
    ):
        family = 2
    else:
        family = 4

    variant = 0
    if (
        tokens & {"sc", "cn", "hans", "zh"}
        or any(s in compact for s in ("cjksc", "sanssc", "sanscn", "hanssc", "hanscn"))
    ):
        variant -= 2
    elif (
        tokens & {"tc", "hk", "tw", "hant", "jp", "kr"}
        or any(s in compact for s in ("cjkjp", "cjkkr", "cjktc", "cjkhk"))
    ):
        variant += 2

    if "regular" in name or "normal" in name:
        variant -= 3
    elif "medium" in name:
        variant -= 1
    if any(w in name for w in ("bold", "semibold", "demibold")):
        variant += 3
    if any(w in name for w in ("light", "thin", "extralight", "ultralight")):
        variant += 4
    if any(w in name for w in ("heavy", "black", "extrabold", "ultrabold")):
        variant += 5
    if "italic" in name or "oblique" in name:
        variant += 6
    if "mono" in tokens:
        variant += 1

    ext_tie = 1 if name.endswith(".ttc") else 0
    return (family, variant, ext_tie, path)


def _pick_ttc_index(path: str) -> int:
    """对 .ttc 字体集合尽量选中简体中文常规子字体，其余返回 0。"""
    if not path.lower().endswith(".ttc"):
        return 0
    best_idx = 0
    best_score: tuple[int, int] | None = None
    for idx in range(8):
        try:
            font = ImageFont.truetype(path, 20, index=idx)
            family, style = font.getname()
        except Exception:  # noqa: BLE001
            break
        fam_l = str(family or "").lower()
        sty_l = str(style or "").lower()
        tokens = set(re.split(r"[^a-z0-9]+", fam_l))
        if tokens & {"sc", "cn", "hans", "simplified"} or "yahei" in fam_l:
            region = 0
        elif tokens & {"tc", "hk", "jp", "kr", "hant"}:
            region = 2
        else:
            region = 1
        weight = 0 if ("regular" in sty_l or not sty_l) else 1
        score = (region, weight)
        if best_score is None or score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _font_supports_cjk(path: str, index: int = 0) -> bool:
    """验证字体文件确实能渲染中文字符（而非全退化为方块 .notdef）。"""
    try:
        font = ImageFont.truetype(path, 20, index=index)
        missing = bytes(font.getmask("\u0378"))
        samples = [bytes(font.getmask(ch)) for ch in ("中", "文", "降")]
    except Exception:  # noqa: BLE001
        return False
    if any(not mask or not any(mask) for mask in samples):
        return False
    if len(set(samples)) < len(samples):
        return False
    if missing and any(mask == missing for mask in samples):
        return False
    return True


def _fc_list_cjk_fonts() -> list[str]:
    """通过 fontconfig（fc-list）查找系统登记的中文字体文件路径。"""
    if not shutil.which("fc-list"):
        return []
    try:
        proc = subprocess.run(
            ["fc-list", ":lang=zh", "-f", "%{file}\n"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:  # noqa: BLE001
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []
    seen: set[str] = set()
    results: list[str] = []
    for raw in proc.stdout.splitlines():
        path = raw.strip()
        if not path or path in seen:
            continue
        if path.lower().endswith(_FONT_EXTS) and os.path.isfile(path):
            seen.add(path)
            results.append(path)
    return results


def _scan_font_dirs(dirs: list[str]) -> list[str]:
    """递归扫描指定字体目录，返回全部 .otf/.ttf/.ttc 路径。"""
    found: list[str] = []
    seen: set[str] = set()
    for root_dir in dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        try:
            for cur_root, _, files in os.walk(root_dir):
                for fname in files:
                    if not fname.lower().endswith(_FONT_EXTS):
                        continue
                    full = os.path.join(cur_root, fname)
                    if full in seen:
                        continue
                    seen.add(full)
                    found.append(full)
                    if len(found) >= _MAX_SCAN_FONTS:
                        return found
        except OSError:
            continue
    return found


def _first_valid_cjk(paths: list[str]) -> tuple[str, int] | None:
    for path in sorted(paths, key=_font_priority):
        if not os.path.isfile(path):
            continue
        idx = _pick_ttc_index(path)
        if _font_supports_cjk(path, idx):
            return (path, idx)
    return None


def resolve_cjk_font() -> tuple[str, int] | None:
    """查找可用的中文字体，返回 (路径, ttc索引)；未找到返回 None。

    查找顺序：
      1. 插件/数据目录 fonts/（便于 Docker 持久化自定义字体）
      2. 常见系统固定路径
      3. fontconfig `fc-list :lang=zh`（自动发现思源黑体等任意路径安装的中文字体）
      4. 递归扫描常见字体目录（兜底无 fontconfig 或未运行 fc-cache 的容器）
    """
    global _resolved_cjk_font, _cjk_miss_at, _font_cache_is_cjk
    if _resolved_cjk_font is not None and os.path.isfile(_resolved_cjk_font[0]):
        return _resolved_cjk_font
    if _cjk_miss_at is not None and (time.monotonic() - _cjk_miss_at) < _MISS_RETRY_SECONDS:
        return None

    checked: set[str] = set()

    def _probe(candidates: list[str]) -> tuple[str, int] | None:
        fresh = [p for p in candidates if p not in checked]
        checked.update(fresh)
        return _first_valid_cjk(fresh)

    # 1. 额外自定义目录（如插件 data_dir/fonts）
    result = _probe(_scan_font_dirs(_extra_font_dirs))
    # 2. 常见路径快速命中
    if result is None:
        result = _probe([p for p in _CJK_FONT_CANDIDATES if os.path.isfile(p)])
    # 3. fontconfig 登记的中文字体
    if result is None:
        result = _probe(_fc_list_cjk_fonts())
    # 4. 递归扫描系统/用户字体目录
    if result is None:
        result = _probe(_scan_font_dirs(_DEFAULT_FONT_SEARCH_DIRS))

    if result is not None:
        _resolved_cjk_font = result
        _cjk_miss_at = None
        if not _font_cache_is_cjk:
            _font_cache.clear()
            _font_cache_is_cjk = True
        return result

    _resolved_cjk_font = None
    _cjk_miss_at = time.monotonic()
    return None


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    global _font_cache_is_cjk
    cjk = resolve_cjk_font()
    if size in _font_cache and (_font_cache_is_cjk or cjk is None):
        return _font_cache[size]
    if cjk is not None:
        path, idx = cjk
        try:
            font = ImageFont.truetype(path, size, index=idx)
            _font_cache[size] = font
            _font_cache_is_cjk = True
            return font
        except Exception:  # noqa: BLE001
            pass
    for path in _FALLBACK_FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                _font_cache[size] = font
                _font_cache_is_cjk = False
                return font
            except Exception:  # noqa: BLE001
                continue
    font = ImageFont.load_default()
    _font_cache[size] = font
    _font_cache_is_cjk = False
    return font


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    try:
        return int(draw.textlength(text, font=font))
    except Exception:  # noqa: BLE001
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0]


def _truncate(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> str:
    if _text_width(draw, text, font) <= max_w:
        return text
    ellipsis = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _text_width(draw, text[:mid] + ellipsis, font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ellipsis


def _round_rect(draw: ImageDraw.ImageDraw, xy: tuple, radius: int, **kw: Any) -> None:
    try:
        draw.rounded_rectangle(xy, radius=radius, **kw)
    except Exception:  # noqa: BLE001
        draw.rectangle(xy, **kw)


# ---------- 高度计算 ----------

def _group_sources_by_api_base(
    store: Any, catalog: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """按 api_base 分组；指定目录时只保留匹配的源、实例和模型，不修改仓库。"""
    matches: dict[tuple[str, str], set[str]] = {}
    if catalog is not None:
        for item in catalog:
            matches.setdefault((item["source_id"], item["instance_id"]), set()).add(item["model"])
    groups: dict[str, list[dict[str, Any]]] = {}
    for src in store.sources():
        if catalog is not None:
            instances = []
            for inst in src.get("instances", []):
                names = matches.get((src["id"], inst["id"]), set())
                models = [m for m in inst.get("models", []) if m["name"] in names]
                if models:
                    instances.append({**inst, "models": models})
            if not instances:
                continue
            src = {**src, "instances": instances}
        api_base = str(src.get("api_base", ""))
        groups.setdefault(api_base, []).append(src)
    # 按 api_base 字母排序，与 build_catalog 序号分配顺序一致
    return dict(sorted(groups.items(), key=lambda x: x[0]))


def _calc_height(store: Any, catalog: list[dict[str, Any]] | None = None) -> int:
    h = TITLE_HEIGHT + PADDING + CURRENT_BANNER_H + CARD_GAP
    api_groups = _group_sources_by_api_base(store, catalog)
    if not api_groups:
        h += 100 + CARD_GAP
    for api_base, sources in api_groups.items():
        h += API_BASE_HEADER_H  # api_base 卡片标题
        for src in sources:
            h += SOURCE_SUBHEADER_H  # source 小标题（site）
            for inst in src.get("instances", []):
                h += INSTANCE_ROW_H  # 实例行
                models = inst.get("models", []) or []
                h += MODEL_ROW_H * max(len(models), 1)
        h += CARD_GAP
    h += FOOTER_H
    return h


# ---------- 主渲染 ----------

def render_catalog_image(
    store: Any, umo: str | None = None,
    *, catalog: list[dict[str, Any]] | None = None,
) -> str:
    """渲染目录为 PNG；可传入筛选目录，保留原有全局序号。"""
    full_catalog = store.build_catalog()
    api_groups = _group_sources_by_api_base(store, catalog)
    height = _calc_height(store, catalog)
    catalog = full_catalog if catalog is None else catalog
    total_models = len(catalog)
    total_sources = sum(len(sources) for sources in api_groups.values())
    default_inst = store.data.get("default_instance", "")
    default_model = store.data.get("default_model", "")
    override_id = store.get_conversation_override(umo) if umo else None

    # 解析当前真正生效的模型（优先级：请求指定 → 会话override → 全局默认 → 兜底）
    current_routed = store.resolve(umo=umo)
    current_instance_id = current_routed["instance"]["id"] if current_routed else ""
    current_model_name = current_routed["model_name"] if current_routed else ""
    # 找到当前模型的全局序号
    current_num = None
    for item in full_catalog:
        if item["instance_id"] == current_instance_id and item["model"] == current_model_name:
            current_num = item["num"]
            break

    img = Image.new("RGB", (WIDTH, height), BG)
    draw = ImageDraw.Draw(img)

    # 字体
    f_title = _load_font(22)
    f_subtitle = _load_font(13)
    f_source = _load_font(15)
    f_source_small = _load_font(12)
    f_instance = _load_font(14)
    f_model = _load_font(13)
    f_badge = _load_font(12)
    f_tag = _load_font(10)

    y = 0

    # ===== 标题栏 =====
    draw.rectangle([0, 0, WIDTH, TITLE_HEIGHT], fill=TITLE_BG_TOP)
    # 渐变效果（用多条横线模拟）
    for i in range(TITLE_HEIGHT):
        r = int(0x5B + (0x7B - 0x5B) * i / TITLE_HEIGHT)
        g = int(0x7F + (0x5B - 0x7F) * i / TITLE_HEIGHT)
        b = int(0xFF + (0xFF - 0xFF) * i / TITLE_HEIGHT)
        draw.line([(0, i), (WIDTH, i)], fill=(r, g, b))
    draw.text((PADDING + 4, 14), "LLM 供应商管理", font=f_title, fill="#FFFFFF")
    stat = f"{total_sources} 个源 · {total_models} 个模型"
    sw = _text_width(draw, stat, f_subtitle)
    draw.text((WIDTH - PADDING - sw - 4, 24), stat, font=f_subtitle, fill="#E0E7FF")
    y = TITLE_HEIGHT + PADDING

    # ===== 当前使用中横幅（醒目绿色）=====
    banner_top = y
    banner_bottom = y + CURRENT_BANNER_H
    # 浅绿色背景
    _round_rect(draw, (PADDING, banner_top, WIDTH - PADDING, banner_bottom),
                10, fill="#E8F7E8", outline="#52C41A", width=2)
    # 左侧绿色圆点 + "当前使用中"
    draw.ellipse((PADDING + 18, banner_top + 20, PADDING + 30, banner_top + 32),
                 fill="#52C41A")
    draw.text((PADDING + 38, banner_top + 16), "当前使用中", font=f_source,
              fill="#237804")
    # 右侧：序号徽章 + 模型名 + 实例id
    if current_num is not None and current_model_name:
        # 序号徽章
        num_text = str(current_num)
        nw = max(30, _text_width(draw, num_text, f_badge) + 14)
        _round_rect(draw, (WIDTH - PADDING - 200 - nw, banner_top + 14,
                           WIDTH - PADDING - 200, banner_top + CURRENT_BANNER_H - 14),
                    6, fill="#52C41A")
        ntx = WIDTH - PADDING - 200 - nw + (nw - _text_width(draw, num_text, f_badge)) // 2
        draw.text((ntx, banner_top + 17), num_text, font=f_badge, fill="#FFFFFF")
        # 模型名
        model_text = _truncate(draw, current_model_name, f_source, 180)
        draw.text((WIDTH - PADDING - 190, banner_top + 16), model_text,
                  font=f_source, fill="#1A1B1C")
        # 实例id（小字）
        inst_text = _truncate(draw, current_instance_id, f_tag, 190)
        draw.text((WIDTH - PADDING - 190, banner_top + 36), inst_text,
                  font=f_tag, fill="#6B7280")
    else:
        draw.text((WIDTH - PADDING - 200, banner_top + 18), "（未配置模型）",
                  font=f_source, fill="#9CA3AF")
    y = banner_bottom + CARD_GAP

    # ===== 空态 =====
    if total_sources == 0:
        card_h = 100
        _round_rect(draw, (PADDING, y, WIDTH - PADDING, y + card_h), CARD_RADIUS,
                    fill=CARD_BG, outline=CARD_BORDER)
        msg = "尚未配置任何后端"
        mw = _text_width(draw, msg, f_instance)
        draw.text(((WIDTH - mw) // 2, y + 30), msg, font=f_instance, fill=TEXT_SECONDARY)
        hint = "用 /llmm import 从系统配置导入，或 /llmm add 手动添加"
        hw = _text_width(draw, hint, f_tag)
        draw.text(((WIDTH - hw) // 2, y + 58), hint, font=f_tag, fill=TEXT_MUTED)
        return _save(img)

    # ===== API Base 卡片（按 api_base 分组，同 api_base 下多个 source 合并显示）=====
    for api_base, sources in api_groups.items():
        # 计算卡片高度
        card_h = API_BASE_HEADER_H
        for src in sources:
            card_h += SOURCE_SUBHEADER_H
            for inst in src.get("instances", []):
                card_h += INSTANCE_ROW_H
                models = inst.get("models", []) or []
                card_h += MODEL_ROW_H * max(len(models), 1)

        card_top = y
        card_bottom = y + card_h
        _round_rect(draw, (PADDING, card_top, WIDTH - PADDING, card_bottom),
                    CARD_RADIUS, fill=CARD_BG, outline=CARD_BORDER)

        # --- API Base 标题（一级）---
        header_y = card_top
        base_text = _truncate(draw, api_base or "?", f_source, WIDTH - PADDING * 2 - 120)
        draw.text((PADDING + 14, header_y + 13), base_text, font=f_source, fill=TEXT_PRIMARY)
        # 源数量
        src_count_tag = f"{len(sources)} 个源"
        stw = _text_width(draw, src_count_tag, f_source_small)
        draw.text((WIDTH - PADDING - stw - 14, header_y + 16), src_count_tag,
                  font=f_source_small, fill=TEXT_MUTED)
        # 分隔线
        draw.line([(PADDING + 10, header_y + API_BASE_HEADER_H - 1),
                   (WIDTH - PADDING - 10, header_y + API_BASE_HEADER_H - 1)],
                  fill="#F0F2F5")

        iy = header_y + API_BASE_HEADER_H

        # --- 每个 source（二级小标题，显示 site）---
        for src in sources:
            src_enabled = src.get("enabled", True)
            site = str(src.get("site", ""))
            # source 小标题
            sub_header_text = f"└─ {site}"
            draw.text((PADDING + 20, iy + 6), sub_header_text, font=f_instance,
                      fill=TEXT_SECONDARY if src_enabled else DISABLED_TEXT)
            # 类型标签
            type_tag = str(src.get("type", "?"))
            type_tag = _truncate(draw, type_tag, f_tag, 140)
            ttw = _text_width(draw, type_tag, f_tag)
            draw.text((WIDTH - PADDING - ttw - 14, iy + 9), type_tag,
                      font=f_tag, fill=TEXT_MUTED if src_enabled else DISABLED_TEXT)
            iy += SOURCE_SUBHEADER_H

            # --- 实例（三级）---
            for inst in src.get("instances", []):
                inst_id = str(inst.get("id", "?"))
                inst_enabled = inst.get("enabled", True) and src_enabled
                is_default = (inst_id == default_inst and default_model == "")
                is_override = (inst_id == override_id)
                row_bg = HIGHLIGHT_BG if (is_default or is_override) else None

                if row_bg:
                    draw.rectangle([PADDING + 1, iy, WIDTH - PADDING - 1,
                                    iy + INSTANCE_ROW_H], fill=row_bg)

                draw.text((PADDING + 44, iy + 7), "└─", font=f_model,
                          fill=TEXT_MUTED if inst_enabled else DISABLED_TEXT)
                inst_text = _truncate(draw, inst_id, f_model, WIDTH - PADDING * 2 - 200)
                draw.text((PADDING + 68, iy + 7), inst_text, font=f_model,
                          fill=TEXT_PRIMARY if inst_enabled else DISABLED_TEXT)

                # 状态标签
                tag_x = PADDING + 68 + _text_width(draw, inst_text, f_model) + 8
                if is_override:
                    _draw_tag(draw, tag_x, iy + 8, "本会话", f_tag, ACCENT, "#FFFFFF")
                    tag_x += 60
                elif is_default:
                    _draw_tag(draw, tag_x, iy + 8, "默认", f_tag, SUCCESS, "#FFFFFF")
                    tag_x += 48
                if not inst_enabled:
                    _draw_tag(draw, tag_x, iy + 8, "停用", f_tag, "#D9D9D9", "#999999")

                iy += INSTANCE_ROW_H

                # --- 模型（四级）---
                models = inst.get("models", []) or []
                if not models:
                    draw.text((PADDING + 80, iy + 8), "（暂无模型）", font=f_model,
                              fill=TEXT_MUTED)
                    iy += MODEL_ROW_H
                    continue

                for item in catalog:
                    if item["source_id"] != src["id"] or item["instance_id"] != inst_id:
                        continue
                    model_name = item["model"]
                    disabled = item["disabled"]
                    is_cur = (not disabled and inst_id == current_instance_id
                              and model_name == current_model_name)
                    mrow_bg = HIGHLIGHT_BG if is_cur else None
                    if mrow_bg:
                        draw.rectangle([PADDING + 1, iy, WIDTH - PADDING - 1,
                                        iy + MODEL_ROW_H], fill=mrow_bg)

                    # 序号徽章
                    badge_text = str(item["num"])
                    bw = max(26, _text_width(draw, badge_text, f_badge) + 12)
                    _round_rect(draw, (PADDING + 80, iy + 6,
                                       PADDING + 80 + bw, iy + MODEL_ROW_H - 6),
                                6, fill=BADGE_BG if not disabled else "#D9D9D9")
                    btx = PADDING + 80 + (bw - _text_width(draw, badge_text, f_badge)) // 2
                    draw.text((btx, iy + 8), badge_text, font=f_badge, fill=BADGE_TEXT)

                    # 模型名
                    mx = PADDING + 80 + bw + 10
                    model_text = _truncate(draw, model_name, f_model,
                                            WIDTH - mx - PADDING - 120)
                    draw.text((mx, iy + 8), model_text, font=f_model,
                              fill=TEXT_PRIMARY if not disabled else DISABLED_TEXT)

                    # 能力标签
                    mods = item.get("modalities", [])
                    tag_x2 = mx + _text_width(draw, model_text, f_model) + 8
                    if "tool_use" in mods:
                        _draw_tag(draw, tag_x2, iy + 9, "工具", f_tag, TAG_BG, TAG_TEXT)
                        tag_x2 += 42
                    if "image" in mods:
                        _draw_tag(draw, tag_x2, iy + 9, "视觉", f_tag, TAG_BG, TAG_TEXT)
                        tag_x2 += 42
                    if "audio" in mods:
                        _draw_tag(draw, tag_x2, iy + 9, "语音", f_tag, TAG_BG, TAG_TEXT)

                    # 当前使用中标记
                    if is_cur:
                        _draw_tag(draw, WIDTH - PADDING - 78, iy + 8, "● 使用中",
                                  f_tag, "#52C41A", "#FFFFFF")
                    elif disabled:
                        dis_text = "停用"
                        dw = _text_width(draw, dis_text, f_tag)
                        draw.text((WIDTH - PADDING - dw - 14, iy + 10), dis_text,
                                  font=f_tag, fill=DISABLED_TEXT)

                    iy += MODEL_ROW_H

        y = card_bottom + CARD_GAP

    return _save(img)


def _draw_tag(draw: ImageDraw.ImageDraw, x: int, y: int, text: str,
              font: Any, bg: str, fg: str) -> None:
    tw = _text_width(draw, text, font)
    pad_x, pad_y = 6, 3
    _round_rect(draw, (x, y, x + tw + pad_x * 2, y + font.size + pad_y * 2 + 2),
                4, fill=bg)
    draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=fg)


def _save(img: Image.Image) -> str:
    fd, path = tempfile.mkstemp(suffix=".png", prefix="llm_manager_")
    os.close(fd)
    img.save(path, "PNG", optimize=True)
    return path


# ---------- 故障转移回执卡片 ----------

NOTICE_WIDTH = 680
#: 回执卡片内部按 2 倍尺寸绘制再缩放，边缘更平滑
_NOTICE_SCALE = 2

_TONE_STYLES = {
    "warn": ("#FFF4E8", "#D46B08", "#23262B"),
    "ok": ("#EAF7EE", "#1F7A3D", "#1F7A3D"),
    "muted": ("#F2F3F5", "#6B7280", "#6B7280"),
}


def notice_font_available() -> bool:
    """是否有可显示中文的字体；没有时调用方应回退纯文本。"""
    return resolve_cjk_font() is not None


def _hex_to_rgb(value: str | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, tuple):
        return value
    value = value.lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _mix(
    a: str | tuple[int, int, int],
    b: str | tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    ar, ag, ab = _hex_to_rgb(a)
    br, bg, bb = _hex_to_rgb(b)
    return (
        round(ar + (br - ar) * t),
        round(ag + (bg - ag) * t),
        round(ab + (bb - ab) * t),
    )


def _gradient(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    top: str,
    bottom: str,
) -> None:
    for i in range(height):
        color = _mix(top, bottom, i / max(1, height - 1))
        draw.line([(0, i), (width, i)], fill=color)


def _wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int,
) -> list[str]:
    """按像素宽度逐字换行（模型名通常没有空格，不能按词切）。"""
    if not text:
        return [""]
    lines: list[str] = []
    current = ""
    for ch in text:
        if ch == "\n":
            lines.append(current)
            current = ""
            continue
        trial = current + ch
        if current and _text_width(draw, trial, font) > max_w:
            lines.append(current)
            current = ch
        else:
            current = trial
    lines.append(current)
    return lines


def render_notice_image(notice: dict[str, Any]) -> str:
    """把故障转移回执渲染成卡片图片。

    notice 结构：{title, subtitle, accent, accent2, rows, footer}，其中
    rows 为 [{label, value, note, tone}]，tone 取 warn/ok/muted。
    只展示路由与模型名，不包含任何密钥。
    """
    if not notice_font_available():
        raise RuntimeError("未找到可用的中文字体")

    scale = _NOTICE_SCALE
    width = NOTICE_WIDTH * scale
    outer = 20 * scale
    card_pad = 22 * scale

    accent = str(notice.get("accent") or "#5B8FF9")
    accent2 = str(notice.get("accent2") or "#8FAEFF")
    title = str(notice.get("title") or "故障转移")
    subtitle = str(notice.get("subtitle") or "")
    footer = str(notice.get("footer") or "回执可在插件配置 fallback_notify 中关闭")
    rows = [row for row in (notice.get("rows") or []) if isinstance(row, dict)]

    f_title = _load_font(27 * scale)
    f_subtitle = _load_font(13 * scale)
    f_label = _load_font(12 * scale)
    f_value = _load_font(17 * scale)
    f_note = _load_font(11 * scale)
    f_footer = _load_font(11 * scale)

    measure = ImageDraw.Draw(Image.new("RGB", (8, 8), "#FFFFFF"))
    inner_w = width - outer * 2 - card_pad * 2
    line_h = int(17 * scale * 1.5)
    label_block_h = 24 * scale

    prepared: list[tuple[str, list[str], str, str, int]] = []
    for row in rows:
        label = str(row.get("label") or "")
        value = str(row.get("value") or "")
        note = str(row.get("note") or "")
        tone = str(row.get("tone") or "muted")
        value_lines = _wrap_text(measure, value, f_value, inner_w)
        row_h = label_block_h + 4 * scale + len(value_lines) * line_h + 16 * scale
        prepared.append((label, value_lines, note, tone, row_h))

    card_h = card_pad * 2 + sum(item[4] for item in prepared)
    if prepared:
        card_h -= 16 * scale  # 去掉最后一行多余的底部间距
    header_h = 96 * scale
    card_top = header_h + 14 * scale
    footer_y = card_top + card_h + 14 * scale
    total_h = footer_y + 16 * scale + 12 * scale

    img = Image.new("RGB", (width, total_h), "#F7F8FA")
    draw = ImageDraw.Draw(img)
    # 浅色底：上半部分带主题色，向下淡出到灰白
    _gradient(draw, width, total_h, _mix(accent, "#FFFFFF", 0.90), "#F7F8FA")
    _gradient(draw, width, header_h, accent, accent2)

    # 标题栏装饰圆
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse(
        (width - 150 * scale, -55 * scale, width + 15 * scale, 110 * scale),
        fill=(255, 255, 255, 28),
    )
    od.ellipse(
        (width - 55 * scale, 45 * scale, width + 90 * scale, 190 * scale),
        fill=(255, 255, 255, 16),
    )
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    text_x = outer + 8 * scale
    draw.text((text_x, 20 * scale), title, font=f_title, fill="#FFFFFF")
    if subtitle:
        draw.text((text_x, 62 * scale), subtitle, font=f_subtitle,
                  fill=_mix(accent, "#FFFFFF", 0.86))

    # 卡片与轻投影
    _round_rect(
        draw,
        (outer + 2 * scale, card_top + 4 * scale,
         width - outer + 2 * scale, card_top + card_h + 4 * scale),
        18 * scale,
        fill="#E7EAF0",
    )
    _round_rect(
        draw,
        (outer, card_top, width - outer, card_top + card_h),
        18 * scale,
        fill="#FFFFFF",
        outline="#ECEEF2",
        width=scale,
    )

    y = card_top + card_pad
    for label, value_lines, note, tone, row_h in prepared:
        note_bg, note_fg, value_fg = _TONE_STYLES.get(tone, _TONE_STYLES["muted"])
        draw.text((outer + card_pad, y + 2 * scale), label, font=f_label,
                  fill="#8A909C")
        if note:
            note_w = _text_width(measure, note, f_note) + 18 * scale
            note_h = 21 * scale
            note_x = width - outer - card_pad
            _round_rect(
                draw,
                (note_x - note_w, y - 1 * scale,
                 note_x, y - 1 * scale + note_h),
                note_h // 2,
                fill=note_bg,
            )
            draw.text(
                (note_x - note_w + 9 * scale, y + 3 * scale),
                note, font=f_note, fill=note_fg,
            )
        vy = y + label_block_h
        for line in value_lines:
            draw.text((outer + card_pad, vy), line, font=f_value, fill=value_fg)
            vy += line_h
        y += row_h

    footer_w = _text_width(measure, footer, f_footer)
    draw.text(
        ((width - footer_w) // 2, footer_y),
        footer, font=f_footer, fill="#A9AFBA",
    )

    out = img.resize((NOTICE_WIDTH, max(1, round(total_h / scale))), Image.LANCZOS)
    return _save(out)
