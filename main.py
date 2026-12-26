"""LLM 供应商统一管理插件主入口。

设计：AstrBot 中只注册一个虚拟 Provider（LLM Manager），全部真实后端、
分组与模型由插件自己的 backends.json 管理；指令层提供三级查看与全局切换。

指令集（全部以 /llmm 开头）：
  list    三级查看（默认图片卡片，-t 纯文本）
  search  按模型名/提供商源ID/站名/地址模糊搜索
  use     全局/会话切换（序号/模型ID/实例ID）
  default 查看/设置全局默认
  add     新增一级源（站名 + base_url + key）
  import  从系统配置(cmd_config.json)导入已有供应商
  resync  从系统配置完全重建（解决手动删除后不同步）
  group   分组实例管理（add/rm/enable/disable）
  model   模型挂载管理（add/rm）
  rm      统一删除（source/instance/model）
  fallback 备选池与故障转移（add/rm/move/clear/on/off/mode/max/cooldown/check/test）
  enable/disable  启停实例
  test    连通性测试
  help    帮助
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
import re
import time
import urllib.parse
from pathlib import Path

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, StarTools, register

from . import manager_provider as _manager_provider
from .manager_provider import (
    LLMManagerProvider,
    PROVIDER_IMPL_VERSION,
    PROVIDER_TYPE_NAME,
    get_store,
    set_degrade_notify,
    set_fallback_timeout,
    set_notice_sender,
    set_store,
    set_verbose_logging,
)
from .register_provider import (
    register_or_replace_provider_adapter,
    unregister_provider_adapter,
)
from .store import DEFAULT_MODALITIES, Store

# Pillow 仅影响卡片图片，不应阻断插件加载；缺失时回退纯文本。
try:
    from .renderer import (
        render_catalog_image,
        render_notice_image,
        resolve_cjk_font,
        set_extra_font_dirs,
    )
except Exception as e:  # noqa: BLE001
    render_catalog_image = None
    render_notice_image = None
    resolve_cjk_font = None
    set_extra_font_dirs = None
    logger.warning("Pillow/renderer 不可用，卡片图片将回退纯文本：%s", e)

PLUGIN_NAME = "astrbot_plugin_llm_manager"
PROVIDER_TEMPLATE_KEY = "LLM Manager"

#: 主插件依赖的 Store API 版本；旧版子模块残留时据此给出明确提示
REQUIRED_STORE_API_VERSION = 1
_REQUIRED_STORE_METHODS = (
    "degraded_model",
    "set_degraded",
    "clear_degraded",
    "route_entry",
    "refresh_if_changed",
)


def _store_api_problems(store: Store) -> list[str]:
    """检查内存中的 Store 是否具备当前插件所需的 API。"""
    problems: list[str] = []
    version = int(getattr(type(store), "STORE_API_VERSION", 0) or 0)
    if version < REQUIRED_STORE_API_VERSION:
        problems.append(
            f"Store API v{version} < 需要的 v{REQUIRED_STORE_API_VERSION}"
        )
    missing = [
        name for name in _REQUIRED_STORE_METHODS
        if not callable(getattr(store, name, None))
    ]
    if missing:
        problems.append("缺少方法：" + "、".join(missing))
    return problems


def _provider_template() -> dict:
    """WebUI 中 LLM Manager 提供商实例的默认配置模板。"""
    return {
        "id": PROVIDER_TYPE_NAME,
        "type": PROVIDER_TYPE_NAME,
        "provider": PROVIDER_TYPE_NAME,
        "provider_type": "chat_completion",
        "enable": True,
        "key": [],
        "api_base": "",
        "timeout": 120,
        "proxy": "",
        "custom_headers": {},
        # 虚拟 Provider 作为路由器对外声明完整能力，
        # 真实模型不支持时由 _filter_by_modalities 降级。
        "modalities": ["text", "tool_use", "image", "audio"],
    }


def _inject_provider_source_template(template_key: str, template: dict) -> None:
    """把 LLM Manager 模板注入 AstrBot WebUI 的 provider_sources 配置模板，
    使用户能在 WebUI 看到并创建 LLM Manager 实例。"""
    try:
        from astrbot.core.config.default import CONFIG_METADATA_2

        config_template = CONFIG_METADATA_2["provider_group"]["metadata"]["provider"][
            "config_template"
        ]
        config_template[template_key] = copy.deepcopy(template)
    except Exception as e:
        logger.warning("注入 WebUI 提供商模板失败（不影响功能）: %s", e)


def _remove_provider_source_template(template_key: str) -> None:
    try:
        from astrbot.core.config.default import CONFIG_METADATA_2

        config_template = CONFIG_METADATA_2["provider_group"]["metadata"]["provider"][
            "config_template"
        ]
        config_template.pop(template_key, None)
    except Exception:
        return


def _register_provider() -> None:
    """把 LLMManagerProvider 注册为 AstrBot 的 provider 类型。"""
    template = _provider_template()
    register_or_replace_provider_adapter(
        provider_type_name=PROVIDER_TYPE_NAME,
        desc="LLM 供应商统一管理（路由/委托）",
        cls_type=LLMManagerProvider,
        default_config_tmpl=template,
        provider_display_name=PROVIDER_TEMPLATE_KEY,
    )
    _inject_provider_source_template(PROVIDER_TEMPLATE_KEY, template)


# 模块加载时立即注册（AstrBot 加载插件时执行）
_register_provider()


def _command_argv(event: AstrMessageEvent, subcommand: str, fallback: str = "") -> list[str]:
    """解析 `/llmm <subcommand>` 之后的完整参数列表。

    AstrBot 会把消息按空格逐个映射到位置参数，单个 `arg: str` 只能拿到
    第一个词。这里优先从原始消息文本解析，保证 add/group/rm 等多参数
    指令完整可用；直接调用（单元测试或旧版本）时退回位置参数。
    """
    tokens = str(getattr(event, "message_str", "") or "").strip().split()
    sub = subcommand.casefold()
    if tokens and tokens[0].lstrip("/／#!").casefold() == sub:
        # 某些调用方会先剥掉 `/llmm`，只留下子命令及参数
        return tokens[1:]
    for i in range(len(tokens) - 1):
        head = tokens[i].lstrip("/／#!").casefold()
        if head.endswith("llmm") and tokens[i + 1].casefold() == sub:
            return tokens[i + 2:]
    return fallback.split()


def _alias_argv(
    event: AstrMessageEvent,
    names: tuple[str, ...],
    fallback: str = "",
) -> list[str]:
    """取 `/llmm <短名>` 之后的参数。

    短名与全称共用同一套参数解析：优先读原始消息，保证多参数完整；
    调用方已剥掉命令前缀时退回位置参数。
    """
    tokens = str(getattr(event, "message_str", "") or "").strip().split()
    if tokens and tokens[0].lstrip("/／#!").casefold() in names:
        # 某些调用方会先剥掉 `/llmm`，只留下短名及参数
        return tokens[1:]
    for i in range(len(tokens) - 1):
        head = tokens[i].lstrip("/／#!").casefold()
        if not head.endswith("llmm"):
            continue
        if tokens[i + 1].casefold() in names:
            return tokens[i + 2:]
        break
    return str(fallback or "").split()


def _modality_mark(modalities: list[str] | None) -> str:
    """模型能力标记（工具/视觉/语音），用于纯文本列表显示。"""
    marks = []
    if "tool_use" in (modalities or DEFAULT_MODALITIES):
        marks.append("工具")
    if "image" in (modalities or []):
        marks.append("视觉")
    if "audio" in (modalities or []):
        marks.append("语音")
    return ("·" + "/".join(marks)) if marks else ""


def _render_tree(store: Store, umo: str | None = None) -> str:
    """纯文本三级树渲染（/llmm list -t 使用）。"""
    lines: list[str] = []

    override = store.get_conversation_override(umo) if umo else None
    override_id = override["instance_id"] if override else ""
    default_inst = store.data.get("default_instance", "")
    default_model = store.data.get("default_model", "")

    # 当前生效的模型（用于标记 ● 使用中）
    current_routed = store.resolve(umo=umo)
    cur_instance_id = current_routed["instance"]["id"] if current_routed else ""
    cur_model_name = current_routed["model_name"] if current_routed else ""

    # 按 api_base 分组显示（与图片渲染一致）
    api_groups: dict[str, list[dict]] = {}
    for src in store.sources():
        api_base = str(src.get("api_base", ""))
        api_groups.setdefault(api_base, []).append(src)
    api_groups = dict(sorted(api_groups.items(), key=lambda x: x[0]))

    for api_base, sources in api_groups.items():
        lines.append(f"🔗 {api_base}  ({len(sources)} 个源)")
        for src in sources:
            src_status = "（停用）" if not src.get("enabled", True) else ""
            lines.append(f" └─ {src.get('site', '?')}  [{src.get('type', '?')}]{src_status}")
            for inst in src.get("instances", []):
                inst_id = inst.get("id", "")
                marks = []
                if inst.get("enabled", True) is False:
                    marks.append("停用")
                elif not src.get("enabled", True):
                    marks.append("源停用")
                if inst_id == default_inst and default_model == "":
                    marks.append("← 默认")
                if override and inst_id == override_id:
                    marks.append("← 本会话")
                mark_txt = f"  [{' '.join(marks)}]" if marks else ""
                lines.append(f"    └─ {inst_id}{mark_txt}")

                models = inst.get("models", [])
                if not models:
                    lines.append("        （暂无模型，用 /llmm model add 挂载）")
                    continue
                for item in store.build_catalog():
                    if item["instance_id"] != inst_id:
                        continue
                    dis = "（停用）" if item["disabled"] else ""
                    cur = ""
                    if not dis and inst_id == cur_instance_id and item["model"] == cur_model_name:
                        cur = "  ● 使用中"
                    lines.append(
                        f"        ├─ [{item['num']}] {item['model']}"
                        f"{_modality_mark(item['modalities'])}{dis}{cur}"
                    )

    if not store.sources():
        lines.append(
            "（尚未配置任何后端。示例：/llmm add DeepSeek https://api.deepseek.com/v1 sk-xxx）"
        )

    total = len(store.build_catalog())
    lines.append(f"—— 共 {len(store.sources())} 个源 / {total} 个模型 ——")
    return "\n".join(lines)


def _fallback_usage() -> str:
    return (
        "故障转移用法：\n"
        "（/llmm f 与 /llmm fallback 等价）\n"
        "  /llmm f                       查看开关、模式与备选池\n"
        "  /llmm f add <目标...>         追加备选（目录序号/实例/模型）\n"
        "  /llmm f rm <池序号...>        删除，支持 2-4 区间\n"
        "  /llmm f mv <池序号> <新位置>  调整优先级\n"
        "  /llmm f clear confirm         清空并关闭\n"
        "  /llmm f on|off                启用/停用\n"
        "  /llmm f mode transient|sticky 切换模式（默认 sticky）\n"
        "  /llmm f max 2-5               总尝试次数（含主模型）\n"
        "  /llmm f cd 0-3600             冷却秒数，0 关闭\n"
        "  /llmm fc | /llmm f c          静态校验，不调用模型\n"
        "  /llmm ft | /llmm f t          主模型 + 备选并行测速（会真实调用）\n"
        "  /llmm f recover               立即探测主模型，正常则解除降级\n"
        "旧写法示例：/llmm fallback add 2 与 /llmm f add 2 等价。"
    )


def _short_help() -> str:
    return (
        "LLM 供应商管理 · 常用指令\n"
        "（短名与全称等价，例如 /llmm ls 也可写 /llmm list）\n"
        "\n"
        "查看 / 切换\n"
        "  /llmm ls            列表（卡片图片）\n"
        "  /llmm ls -t         列表（纯文本，可加关键词过滤）\n"
        "  /llmm s <关键词>    搜索（模型/源ID/站点/地址）\n"
        "  /llmm u <序号>      全局切换\n"
        "  /llmm u <序号> -c   仅当前会话切换\n"
        "  /llmm u             查看当前生效模型\n"
        "  /llmm d <序号>      设为全局默认\n"
        "\n"
        "测速 / 统计\n"
        "  /llmm t [序号...]   测试当前或指定模型（最多 10 个）\n"
        "  /llmm ft            主模型 + 备选并行测速（会真实调用）\n"
        "  /llmm st [1d|7d|30d|all]  Token 消耗排行\n"
        "\n"
        "故障转移\n"
        "  /llmm f             查看开关、模式与备选池\n"
        "  /llmm f on|off      启用 / 停用\n"
        "  /llmm f add <序号...>       加入备选\n"
        "  /llmm f rm <池序号...>      移除备选\n"
        "  /llmm f mv <序号> <新位置>  调整优先级\n"
        "  /llmm f clear confirm       清空并关闭\n"
        "  /llmm f mode|max|cd         模式 / 尝试上限 / 冷却\n"
        "  /llmm fc            静态检查，不调用模型\n"
        "\n"
        "更多：/llmm h fb · /llmm h setup · /llmm h full"
    )


def _setup_help() -> str:
    return (
        "配置与管理（写操作仅管理员）\n"
        "  /llmm import                  从系统配置导入已有供应商\n"
        "  /llmm resync                  手动删改供应商后完全重建\n"
        "  /llmm add <站名> <base_url> <key> [类型]   新增后端源\n"
        "  /llmm group add <站名> <分组名> [模型...]  新增分组实例\n"
        "  /llmm group rm|enable|disable <实例id>\n"
        "  /llmm model add|rm <实例id> <模型id>...   挂载 / 移除模型\n"
        "  /llmm enable|disable <实例id>   启停实例\n"
        "  /llmm rm source|instance|model ...  删除\n"
        "  /llmm h full                  查看完整说明"
    )


def _full_help() -> str:
    return (
        "LLM 供应商管理 · 完整指令\n"
        "三级结构：API Base URL → 实例(站名_分组名) → 模型[全局序号]\n"
        "短名与全称等价，以下按短名列出。\n"
        "\n"
        "查看 / 切换\n"
        "  /llmm ls | list [关键词] [-t]      三级卡片；-t 纯文本\n"
        "  /llmm s | search <关键词...>       模糊搜索（模型/源ID/站点/地址）\n"
        "  /llmm u | use <序号|模型id|实例id> [-c]   切换；-c 仅本会话\n"
        "  /llmm u global                     清除会话切换\n"
        "  /llmm d | default <目标>           设置全局默认\n"
        "\n"
        "故障转移\n"
        "  /llmm f | fallback                 查看状态\n"
        "  /llmm f add <目标...>              追加备选\n"
        "  /llmm f rm <池序号...>             删除，支持 1-3 区间\n"
        "  /llmm f mv <池序号> <新位置>       调整优先级\n"
        "  /llmm f clear confirm              清空并关闭\n"
        "  /llmm f on|off                     启用 / 停用\n"
        "  /llmm f mode transient|sticky      切换模式（默认 sticky）\n"
        "  /llmm f max 2-5                    总尝试次数（含主模型）\n"
        "  /llmm f cd 0-3600                  冷却秒数，0 关闭\n"
        "  /llmm fc | f check                 静态校验，不调用模型\n"
        "  /llmm ft | f test                  主模型 + 备选并行测速\n"
        "\n"
        "统计 / 测速\n"
        "  /llmm st | stats [1d|7d|30d|all]   Token 消耗排行\n"
        "  /llmm t | test [目标...]           连通性与时延测试\n"
        "\n"
        "管理\n"
        "  /llmm h setup                      配置与管理指令\n"
        "配置存放：data/plugin_data/astrbot_plugin_llm_manager/backends.json"
    )


def _apply_fallback_config(store: Store, config: dict) -> None:
    """把插件配置（WebUI）的故障转移模式与冷却应用为启动值。

    指令 /llmm fallback mode|cooldown 的改动是运行时行为，
    重启后仍以插件配置为准；非法或缺省的值保持现状不变。
    """
    fb = store.fallback_config()
    mode = str(config.get("fallback_mode") or "").strip().lower()
    if mode and mode != fb["mode"] and store.set_fallback_mode(mode):
        logger.info("[LLM Manager] 故障转移模式按插件配置设为 %s", fb["mode"])

    try:
        cooldown = int(config.get("fallback_cooldown_seconds", fb["cooldown_seconds"]))
    except (TypeError, ValueError):
        cooldown = fb["cooldown_seconds"]
    if cooldown != fb["cooldown_seconds"] and store.set_fallback_cooldown(cooldown):
        logger.info("[LLM Manager] 故障转移冷却按插件配置设为 %s 秒", cooldown)

    if fb["mode"] == "sticky" and int(fb["cooldown_seconds"]) == 0:
        logger.warning(
            "[LLM Manager] sticky 模式下冷却为 0：每轮都会先探测主模型，"
            "主模型故障时每条请求都要等一次主模型超时才切换。"
            "建议保留至少 30 秒，或把模式改为 transient。"
        )


def _parse_pool_indexes(tokens: list[str]) -> tuple[list[int], list[str]]:
    """解析池序号，支持 `1`、`1 3`、`2-4`、`1,3`；返回 (序号, 无效项)。"""
    indexes: list[int] = []
    invalid: list[str] = []
    for token in tokens:
        for part in str(token).replace("，", ",").split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                left, _, right = part.partition("-")
                left, right = left.strip(), right.strip()
                if not (left.isdigit() and right.isdigit()):
                    invalid.append(part)
                    continue
                start, end = int(left), int(right)
                if start <= 0 or end < start or end - start > 100:
                    invalid.append(part)
                    continue
                for number in range(start, end + 1):
                    if number not in indexes:
                        indexes.append(number)
            elif part.isdigit() and int(part) > 0:
                number = int(part)
                if number not in indexes:
                    indexes.append(number)
            else:
                invalid.append(part)
    return indexes, invalid


def _render_fallback(store: Store, umo: str | None = None) -> str:
    """渲染故障转移配置与备选池状态。"""
    fb = store.fallback_config()
    enabled = bool(fb.get("enabled"))
    mode = str(fb.get("mode") or "sticky")
    attempts = int(fb.get("max_attempts") or 3)
    cooldown = int(fb.get("cooldown_seconds") or 0)

    default = store.resolve(umo=None)
    primary_num = None
    if default:
        for catalog_item in store.build_catalog():
            if (
                catalog_item["instance_id"] == default["instance"]["id"]
                and catalog_item["model"] == default["model_name"]
            ):
                primary_num = catalog_item["num"]
                break
    primary_text = "（尚未配置）"
    if default:
        primary_text = f"{default['instance']['id']}/{default['model_name']}"
        if primary_num is not None:
            primary_text = f"[{primary_num}] {primary_text}"
    def _fmt_dur(sec: int) -> str:
        if sec < 120:
            return f"{sec} 秒"
        if sec < 3600:
            m, s = divmod(sec, 60)
            return f"{m} 分 {s} 秒" if s else f"{m} 分"
        h, rem = divmod(sec, 3600)
        m = rem // 60
        return f"{h} 小时 {m} 分" if m else f"{h} 小时"

    mode_text = (
        "主模型失败时全局降级到备选池首个可用模型，冷却到期后后台静默探活恢复"
        if mode == "sticky"
        else "每轮先试主模型，失败才临时降级"
    )
    cooldown_text = f"{cooldown} 秒" + ("（已关闭）" if cooldown == 0 else "（连续失败指数退避）")
    if cooldown == 0 and mode == "sticky":
        cooldown_text += "（sticky 下每轮都会先探测主模型）"

    lines = [
        f"故障转移：{'开启' if enabled else '关闭'}"
        + ("" if enabled else "（备选池保留，/llmm f on 开启）"),
        f"模式：{mode}（{mode_text}）",
        f"主模型：{primary_text}",
        f"尝试上限：{attempts}（含主模型） · 冷却：{cooldown_text}",
    ]

    if default:
        def_inst = default["instance"]["id"]
        def_model = default["model_name"]
        def_src = (default.get("source") or {}).get("id", "")
        is_probing_fn = getattr(store, "is_probing", None)
        if callable(is_probing_fn) and is_probing_fn(def_inst, def_model):
            lines.append("主模型状态：后台静默探活中...")
        remaining = store.cooldown_remaining(def_inst, def_model, def_src)
        if remaining > 0:
            streak_fn = getattr(store, "fail_streak", None)
            streak = streak_fn(def_inst, def_model, def_src) if callable(streak_fn) else 0
            extra = f"（连续失败 {streak} 次，退避中）" if streak > 1 else ""
            lines.append(f"主模型冷却：剩余 {_fmt_dur(remaining)}{extra}")

    degraded = store.degraded_model()
    if degraded:
        lines.append(
            f"全局降级：{degraded['instance_id']}/{degraded['model']}"
            "（所有会话共用，冷却到期后台探活恢复；/llmm f recover 可立即探测）"
        )

    override = store.get_conversation_override(umo) if umo else None
    if override and override.get("model"):
        lines.append(
            f"当前会话：{override['instance_id']}/{override['model']}（手动切换）"
        )
        lines.append("  恢复全局默认：/llmm u global")

    statuses = store.fallback_status()
    if not statuses:
        lines.extend([
            "",
            "备选池为空。用 /llmm f add <目录序号> 添加。",
        ])
        return "\n".join(lines)

    lines.extend(["", f"备选池（{len(statuses)}）："])
    has_bad = False
    for item in statuses:
        num = f"  [{item['num']}]" if item["num"] is not None else ""
        if item["status"] == "missing":
            status = "失效（实例或模型已删除）"
            has_bad = True
        elif item["status"] == "disabled":
            status = "停用（运行时跳过）"
            has_bad = True
        elif item["cooldown"] > 0:
            status = f"冷却中 {item['cooldown']}s"
        else:
            status = "可用"
        lines.append(
            f"  {item['index']}. {item['instance_id']}/{item['model']}"
            f"{num}  {status}"
        )
    if has_bad:
        lines.append("失效/停用条目会被跳过，可用 /llmm fc 查看详情。")
    return "\n".join(lines)


def _resolve_and_apply(
    store: Store,
    event: AstrMessageEvent,
    target: str,
    conv_only: bool,
) -> str:
    """解析切换目标并应用（全局或会话级）。"""
    if target == "global":
        umo = event.unified_msg_origin
        cleared = store.clear_conversation_override(umo)
        had_degraded = store.clear_degraded()
        default = store.resolve(umo=None)
        if default is not None:
            store.clear_cooldown(
                default["instance"]["id"],
                default["model_name"],
                (default.get("source") or {}).get("id", ""),
            )
        cur = store.data.get("default_instance", "")
        if cleared or had_degraded:
            return f"已恢复到全局默认：{cur or '（未设置）'}"
        return f"本会话本就没有独立切换，全局默认：{cur or '（未设置）'}"

    item = store.find_in_catalog(target)
    if item is None:
        return (
            f"未找到目标 {target!r}。可用：模型序号（/llmm ls 查看）、模型 ID、"
            "实例 ID（站名_分组名）。"
        )

    umo = event.unified_msg_origin
    if conv_only:
        store.set_conversation_override(umo, target)
        return f"本会话已切换到 [{item['num']}] {item['model']}（{item['instance_id']}）。"

    store.set_default(target)
    return f"已全局切换到 [{item['num']}] {item['model']}（{item['instance_id']}）。"


_TOOL_BLOCKED_COMMANDS = frozenset({
    "add", "rm", "remove", "del", "delete",
    "import", "resync", "group", "model", "enable", "disable",
})
_TOOL_MAX_TEXT_CHARS = 3500
_TOOL_MAX_LIST_INLINE = 25
_TOOL_MAX_SEARCH_LINES = 30
_TOOL_MAX_SILENT_LINES = 60
_PUBLIC_TEST_COOLDOWN_SECONDS = 10.0

_SENSITIVE_HEADER_KEYWORDS = ("auth", "key", "token", "secret", "cookie", "pass")
_ERR_URL_RE = re.compile(r"(?:https?|socks5h?)://[^\s'\"<>)}\]]+", re.IGNORECASE)
_ERR_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_?key|key|token|access_token|secret|auth)=)[^&\s'\"<>)}\]]+",
    re.IGNORECASE,
)
_ERR_BEARER_RE = re.compile(r"(\bBearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE)
_ERR_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{12,}|gsk_[A-Za-z0-9_\-]{8,}"
    r"|xai-[A-Za-z0-9_\-]{8,}|ms-[A-Za-z0-9_\-]{8,})\b"
)
_ERR_KV_SECRET_RE = re.compile(
    r"((?:api[_-]?key|secret|access[_-]?token|authorization)\s*[:=]\s*['\"]?)"
    r"[^\s'\",;)}\]]{6,}",
    re.IGNORECASE,
)
_ERR_STATUS_RE = re.compile(r"(?<![\d.])([45]\d{2})(?![\d.])")


def _sanitize_error_text(
    exc_or_text: BaseException | str | None,
    source: dict | None = None,
    max_len: int = 240,
) -> str:
    """对测速等场景的报错文本脱敏：抹掉密钥、URL、api_base、代理和敏感请求头。"""
    if exc_or_text is None:
        return "未知错误"
    if isinstance(exc_or_text, BaseException):
        raw = str(exc_or_text).strip() or type(exc_or_text).__name__
    else:
        raw = str(exc_or_text).strip()
    if not raw:
        return "未知错误"

    text = raw
    if isinstance(source, dict):
        secrets: list[str] = []
        for k in source.get("key") or []:
            ks = str(k or "").strip()
            if len(ks) >= 4:
                secrets.append(ks)
                encoded = urllib.parse.quote(ks, safe="")
                if encoded != ks:
                    secrets.append(encoded)
        for hk, hv in (source.get("custom_headers") or {}).items():
            hvs = str(hv or "").strip()
            if len(hvs) >= 4 and any(
                w in str(hk).casefold() for w in _SENSITIVE_HEADER_KEYWORDS
            ):
                secrets.append(hvs)
        for secret in sorted(set(secrets), key=len, reverse=True):
            text = text.replace(secret, "***")

        proxy = str(source.get("proxy") or "").strip()
        if proxy:
            text = text.replace(proxy, "<proxy>")
        api_base = str(source.get("api_base") or "").strip()
        if api_base:
            text = text.replace(api_base, "<api_base>")
            parsed = urllib.parse.urlparse(api_base)
            for host in (parsed.netloc, parsed.hostname):
                if host and len(host) >= 4:
                    text = text.replace(host, "<api_host>")

    text = _ERR_URL_RE.sub("<url>", text)
    text = _ERR_QUERY_SECRET_RE.sub(r"\1***", text)
    text = _ERR_BEARER_RE.sub(r"\1***", text)
    text = _ERR_KEY_PREFIX_RE.sub("***", text)
    text = _ERR_KV_SECRET_RE.sub(r"\1***", text)

    text = " ".join(text.split())
    if len(text) > max_len:
        text = text[:max_len].rstrip() + "..."
    return text


def _public_test_error_summary(exc_or_text: BaseException | str | None) -> str:
    """非管理员测速失败时的安全摘要：仅返回故障类别或 HTTP 状态码，不回传原始报错。"""
    if exc_or_text is None:
        return "请求失败（详情请由管理员查看日志）"
    text = str(exc_or_text).strip()
    if text in ("源或实例被停用",):
        return text
    lowered = text.casefold()
    if any(
        w in lowered
        for w in (
            "timeout", "timed out", "connect", "connection",
            "network", "dns", "eof", "reset by peer", "ssl",
            "超时", "连接", "网络",
        )
    ):
        return "超时或网络异常"
    if any(
        w in lowered
        for w in (
            "model_unavailable", "model is unavailable", "model_blocked",
            "per-model cooldown", "no available channel", "无可用渠道",
            "模型不可用", "模型冷却",
        )
    ):
        return "模型冷却或不可用"
    if any(
        w in lowered
        for w in (
            "429", "rate limit", "rate_limit", "too many requests",
            "usage exceeds frequency", "exceeds frequency", "frequency limit",
            "限流", "频率限制", "请求过于频繁",
        )
    ):
        return "HTTP 429（触发限流）" if "429" in lowered else "触发限流"
    if any(
        w in lowered
        for w in (
            "unauthorized", "invalid api key", "authentication",
            "insufficient", "quota", "balance", "billing", "额度", "鉴权",
        )
    ):
        return "鉴权或额度异常"
    match = _ERR_STATUS_RE.search(text)
    if match:
        return f"HTTP {match.group(1)}"
    if any(w in lowered for w in ("not found", "does not exist", "model_not_found")):
        return "模型不可用"
    if any(
        w in lowered
        for w in ("server error", "bad gateway", "service unavailable", "overloaded")
    ):
        return "服务端错误"
    return "请求失败（详情请由管理员查看日志）"


def _coerce_bool(value, default: bool = False) -> bool:
    """宽容解析 LLM 传入的布尔参数（兼容 bool / 数字 / 字符串）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in ("true", "1", "yes", "on", "y"):
            return True
        if lowered in ("false", "0", "no", "off", "n", ""):
            return False
    return default


def _parse_tool_command(raw: str) -> tuple[str, list[str]]:
    """把自然语言工具传入的指令文本归一化为 (子命令, 参数列表)。"""
    text = str(raw or "").strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in ("`", "'", '"'):
        text = text[1:-1].strip()
    tokens = text.split()
    if not tokens:
        return "", []
    head = tokens[0].lstrip("/／#!").casefold()
    if head in ("llmm", "llm_manager"):
        tokens = tokens[1:]
    if not tokens:
        return "", []
    sub = tokens[0].lstrip("/／#!").casefold()
    return sub, tokens[1:]


def _truncate_tool_text(text: str, limit: int = _TOOL_MAX_TEXT_CHARS) -> str:
    """限制返回给 LLM 的纯文本长度，避免超长模型列表挤占上下文。"""
    if len(text) <= limit:
        return text
    return (
        text[:limit].rstrip()
        + "\n...（输出较长已截断，请改用 search <关键词> 精准查找或直接调用 list 发送图片卡片）"
    )


class _ToolEventProxy:
    """包装真实事件对象供已有指令处理器复用：隔离自然语言正文并捕获纯文本结果。"""

    def __init__(self, event: AstrMessageEvent, synthetic_message: str) -> None:
        self._event = event
        self.message_str = synthetic_message
        self.unified_msg_origin = getattr(event, "unified_msg_origin", "")

    def is_admin(self):
        attr = getattr(self._event, "is_admin", None)
        return attr() if callable(attr) else attr

    def get_sender_id(self) -> str:
        fn = getattr(self._event, "get_sender_id", None)
        return str(fn()) if callable(fn) else ""

    def plain_result(self, text: str) -> str:
        return str(text)


@register(PLUGIN_NAME, "yabaiqaq", "LLM 供应商三级管理插件：统一后端、分组与模型切换", "3.2.5")
class LLMManagerPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        if set_extra_font_dirs is not None:
            font_dirs = [data_dir / "fonts"]
            if data_dir.parent.name == "plugin_data":
                font_dirs.append(data_dir.parent.parent / "fonts")
            set_extra_font_dirs(font_dirs)
        if resolve_cjk_font is not None:
            font_hit = resolve_cjk_font()
            if font_hit:
                logger.info("[LLM Manager] 卡片渲染中文字体：%s", font_hit[0])
            else:
                logger.warning(
                    "[LLM Manager] 未发现可用中文字体，降级回执将回退纯文本；"
                    "可在系统安装中文字体，或将 .ttf/.otf/.ttc 放入 %s",
                    data_dir / "fonts",
                )
        store = Store(data_dir / "backends.json")
        set_store(store)
        set_verbose_logging(bool(config.get("verbose_routing_log", True)))
        set_fallback_timeout(config.get("fallback_timeout_seconds", 120))
        set_degrade_notify(bool(config.get("fallback_notify", True)))
        set_notice_sender(self._send_fallback_notice)
        _apply_fallback_config(store, config)

        self._rebuild_stale_provider()

        # 兜底：若仍能读到旧版子模块的 Store 实现，说明热重载没换掉它们。
        problems = _store_api_problems(store)
        if problems:
            logger.error(
                "[LLM Manager] 检测到旧版插件子模块仍在内存中（%s）。"
                "请完整停止并重启 AstrBot；backends.json 数据无需删除。",
                "；".join(problems),
            )
        logger.info("LLM Manager 插件已加载，配置仓库：%s", data_dir / "backends.json")

    def _rebuild_stale_provider(self) -> None:
        """更新插件后主动重建仍在运行的旧 Provider 实例。

        AstrBot 热重载会重新导入插件子模块，但 Provider 实例是启动时由
        provider_manager 创建并缓存的（provider_insts / curr_provider_inst），
        重载不会重建，聊天请求仍由旧代码处理。这里对比实例记录的实现版本
        和模块对象，发现旧实例就调用 provider_manager.reload 重建，免去
        完整重启。
        """
        manager = getattr(self.context, "provider_manager", None)
        if manager is None:
            return
        stale: list[dict] = []
        for inst in list(getattr(manager, "provider_insts", []) or []):
            cfg = getattr(inst, "provider_config", None) or {}
            if cfg.get("type") != PROVIDER_TYPE_NAME:
                continue
            if (
                getattr(inst, "_impl_module", None) is _manager_provider
                and getattr(inst, "_impl_version", None) == PROVIDER_IMPL_VERSION
            ):
                continue
            stale.append(dict(cfg))
        if not stale:
            return
        reload_fn = getattr(manager, "reload", None)
        if not callable(reload_fn):
            logger.error(
                "[LLM Manager] 检测到旧 Provider 实例，但当前 AstrBot 版本不支持"
                "自动重建；请完整停止并重启 AstrBot 后新版本才会生效。"
            )
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.error(
                "[LLM Manager] 检测到旧 Provider 实例但当前无事件循环；"
                "请完整停止并重启 AstrBot 后新版本才会生效。"
            )
            return
        for cfg in stale:
            loop.create_task(self._reload_provider_instance(reload_fn, cfg))

    async def _reload_provider_instance(self, reload_fn, provider_config: dict) -> None:
        provider_id = str(provider_config.get("id") or "")
        try:
            await reload_fn(provider_config)
        except Exception as e:  # noqa: BLE001
            logger.error(
                "[LLM Manager] 自动重建 Provider（%s）失败（%s）。请完整停止并重启 "
                "AstrBot，否则聊天仍由旧版本代码处理。",
                provider_id,
                type(e).__name__,
            )
            return
        logger.info(
            "[LLM Manager] 检测到旧 Provider 实例（%s），已自动重建，无需完整重启。",
            provider_id,
        )

    async def _send_fallback_notice(self, session: str, notice) -> None:
        """把故障转移回执作为独立消息发到会话。

        优先渲染成图片卡片（只含模型名与失败类别，不含密钥）；Pillow 或
        中文字体不可用时回退纯文本。走 context.send_message 而不是追加到
        回复正文：下游渲染插件只处理 LLM 响应，独立消息不会被画进它的图片。
        """
        from astrbot.core.message.message_event_result import MessageChain

        if isinstance(notice, dict):
            payload = notice
            text = str(notice.get("text") or "").strip()
            rows = notice.get("rows") or []
        else:  # 兼容旧版 Provider 传入纯文本
            payload = {}
            text = str(notice or "").strip()
            rows = []

        img_path = None
        if render_notice_image is not None and rows:
            try:
                img_path = render_notice_image(payload)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[LLM Manager] 回执图片渲染失败，回退纯文本：%s: %s",
                    type(e).__name__,
                    e,
                )
        if img_path:
            try:
                chain = MessageChain().file_image(img_path)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[LLM Manager] 回执图片消息构建失败，回退纯文本：%s: %s",
                    type(e).__name__,
                    e,
                )
                chain = MessageChain().message(text) if text else None
        elif text:
            chain = MessageChain().message(text)
        else:
            return
        if chain is None:
            return
        try:
            await self.context.send_message(session, chain)
        finally:
            if img_path:
                try:
                    os.unlink(img_path)
                except OSError:
                    pass

    async def terminate(self) -> None:
        set_notice_sender(None)
        unregister_provider_adapter(PROVIDER_TYPE_NAME)
        _remove_provider_source_template(PROVIDER_TEMPLATE_KEY)

    # ---------- 权限 ----------

    def _is_bot_admin(self, event: AstrMessageEvent) -> bool:
        """判断发送者是否为 AstrBot 管理员。"""
        # 优先用 event.is_admin()（AstrBot 内置判断）
        try:
            attr = getattr(event, "is_admin", None)
            result = attr() if callable(attr) else attr
            if inspect.isawaitable(result):
                # 某些版本可能改成 async；协程对象恒为真，不能直接当作 True
                close = getattr(result, "close", None)
                if callable(close):
                    close()
            elif result:
                return True
        except Exception:
            pass
        # 兜底：从 bot_config.admins_id 判断
        try:
            sender_id = str(event.get_sender_id())
            bot_config = None
            fn = getattr(self.context, "get_bot_config", None)
            if callable(fn):
                bot_config = fn()
            if inspect.isawaitable(bot_config):
                close = getattr(bot_config, "close", None)
                if callable(close):
                    close()
                bot_config = None
            if bot_config is None:
                bot_config = getattr(self.context, "astrbot_config", None) or {}
            admins_id = bot_config.get("admins_id", []) or []
            return sender_id in [str(a) for a in admins_id]
        except Exception:
            return False

    def _is_allowed(self, event: AstrMessageEvent) -> bool:
        """根据插件配置 admin_only 判断是否允许执行。"""
        if not self.config.get("admin_only", True):
            return True
        return self._is_bot_admin(event)

    def _deny_if_not_admin(self, event: AstrMessageEvent):
        """非管理员时返回拒绝消息，管理员返回 None。"""
        if not self._is_allowed(event):
            return event.plain_result(
                "/llmm 指令仅管理员可用。如需放开，请在插件配置中关闭 admin_only。"
            )
        return None

    # ---------- 指令组 ----------

    @filter.command_group("llmm")
    def llmm(self):
        pass

    # ---------- /llmm list ----------

    @llmm.command("list")
    async def llm_list(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        store = get_store()
        tokens = _command_argv(event, "list", arg)
        text_only = "-t" in tokens
        kw = " ".join(t for t in tokens if t != "-t").strip()

        if text_only:
            lines = [_render_tree(store, event.unified_msg_origin)]
            if kw:
                # 简单过滤：保留含关键词的行 + api_base 标题行 + 汇总行
                lines = [
                    ln for ln in lines[0].split("\n")
                    if kw.lower() in ln.lower() or ln.startswith("🔗") or ln.startswith("——")
                ]
                if len(lines) <= 2:
                    lines = [f"未匹配到含 {kw!r} 的后端/实例/模型。", ""]
            yield event.plain_result("\n".join(lines))
            return

        # 默认：图片卡片渲染
        if render_catalog_image is None:
            yield event.plain_result(
                "Pillow 不可用，已回退纯文本。\n" + _render_tree(store, event.unified_msg_origin)
            )
            return
        try:
            img_path = render_catalog_image(store, event.unified_msg_origin)
        except ImportError:
            yield event.plain_result(
                "Pillow 不可用，已回退纯文本。\n" + _render_tree(store, event.unified_msg_origin)
            )
            return
        except Exception as e:
            logger.warning("渲染列表图片失败，回退纯文本：%s", e)
            yield event.plain_result(
                f"图片渲染失败（{e}），已回退纯文本：\n"
                + _render_tree(store, event.unified_msg_origin)
            )
            return

        try:
            yield event.image_result(img_path)
        finally:
            try:
                os.unlink(img_path)
            except OSError:
                pass

    # ---------- /llmm ls | l（/llmm list 短名）----------

    @llmm.command("ls")
    async def llm_ls(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("ls", "l", "list"), arg)
        async for result in self.llm_list(event, " ".join(argv)):
            yield result

    @llmm.command("l")
    async def llm_l_short(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("l", "ls", "list"), arg)
        async for result in self.llm_list(event, " ".join(argv)):
            yield result

    # ---------- /llmm search ----------

    @llmm.command("search")
    async def llm_search(self, event: AstrMessageEvent, arg: str = ""):
        """/llmm search <关键词...>  模糊搜索模型、提供商源ID、站名或接口地址。"""
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        query = " ".join(_command_argv(event, "search", arg)).strip()
        if not query:
            yield event.plain_result(
                "用法：/llmm s <关键词...>\n"
                "支持匹配：模型名、提供商源 ID / 实例 ID、站名、接口地址\n"
                "例：/llmm s deepseek\n"
                "例：/llmm s 魔搭 deepseek（多个关键词需全部命中，支持跨字段组合）"
            )
            return

        store = get_store()
        items = store.search_models(query)
        if not items:
            yield event.plain_result(
                f"未找到匹配 {query!r} 的模型或提供商源。\n"
                "可缩短关键词重试，或用 /llmm ls 查看已导入的模型。"
            )
            return

        routed = store.resolve(umo=event.unified_msg_origin)
        lines = [f"模型搜索 {query!r}：共 {len(items)} 条匹配"]
        for item in items:
            status = "（停用）" if item["disabled"] else ""
            if (
                not item["disabled"] and routed
                and item["instance_id"] == routed["instance"]["id"]
                and item["model"] == routed["model_name"]
            ):
                status += "  ● 使用中"
            lines.append(
                f"[{item['num']}] {item['model']}"
                f"{_modality_mark(item['modalities'])}{status}\n"
                f"  站点：{item['site']} · 分组：{item['instance_id']}"
            )
        lines.append("序号与 /llmm ls 一致，可用 /llmm u <序号> 切换。")
        if render_catalog_image is None:
            yield event.plain_result(
                "Pillow 不可用，已回退纯文本。\n" + "\n".join(lines)
            )
            return
        try:
            img_path = render_catalog_image(
                store, event.unified_msg_origin, catalog=items,
            )
        except Exception as e:
            logger.warning("渲染搜索图片失败，回退纯文本：%s", e)
            yield event.plain_result("图片渲染失败，已回退纯文本。\n" + "\n".join(lines))
            return

        try:
            yield event.image_result(img_path)
        finally:
            try:
                os.unlink(img_path)
            except OSError:
                pass

    # ---------- /llmm s（/llmm search 短名）----------

    @llmm.command("s")
    async def llm_s(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("s", "search"), arg)
        async for result in self.llm_search(event, " ".join(argv)):
            yield result

    # ---------- /llmm use ----------

    @llmm.command("use")
    async def llm_use(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        tokens = _command_argv(event, "use", arg)
        conv_only = "-c" in tokens
        tokens = [t for t in tokens if t != "-c"]
        store = get_store()

        if not tokens:
            # 不带参数：显示当前状态
            umo = event.unified_msg_origin
            routed = store.resolve(umo=umo)
            override = store.get_conversation_override(umo)
            override_text = "（无）"
            if override:
                override_text = override["instance_id"]
                if override["model"]:
                    override_text += f"/{override['model']}"
            default_inst = store.data.get("default_instance", "")
            default_model = store.data.get("default_model", "")
            if routed:
                lines = [
                    f"当前生效：{routed['model_name']}（{routed['instance']['id']}）",
                    f"  会话 umo：{umo}",
                    f"  全局默认：{default_inst or '（未设置）'}"
                    + (f" / {default_model}" if default_model else " / 实例首个模型"),
                    f"  会话切换：{override_text}",
                    "",
                    "用法：/llmm u <序号|模型id|实例id> [-c]（全称 /llmm use 等价）",
                    "  不带 -c：全局切换；带 -c：仅当前会话；u global 恢复全局默认。",
                ]
                if not default_inst and not override:
                    lines.append("")
                    lines.append(
                        "⚠️ 未设置全局默认，当前用的是兜底（第一个启用模型）。"
                        "建议 /llmm d <序号> 设定。"
                    )
                yield event.plain_result("\n".join(lines))
            else:
                yield event.plain_result("尚未配置模型。请先 /llmm import 或 /llmm add 添加后端。")
            return

        yield event.plain_result(_resolve_and_apply(store, event, tokens[0], conv_only))

    # ---------- /llmm u（/llmm use 短名）----------

    @llmm.command("u")
    async def llm_u(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("u", "use"), arg)
        async for result in self.llm_use(event, " ".join(argv)):
            yield result

    # ---------- /llmm default ----------

    @llmm.command("default")
    async def llm_default(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        target = " ".join(_command_argv(event, "default", arg)).strip()
        store = get_store()
        if not target:
            yield event.plain_result(
                f"当前全局默认：{store.data.get('default_instance') or '（未设置）'}"
                f" / {store.data.get('default_model') or '（实例默认模型）'}"
            )
            return

        item = store.set_default(target)
        if item is None:
            yield event.plain_result(f"未找到目标 {target!r}。")
            return
        yield event.plain_result(
            f"全局默认已设为 [{item['num']}] {item['model']}（{item['instance_id']}）。"
        )

    # ---------- /llmm d（/llmm default 短名）----------

    @llmm.command("d")
    async def llm_d(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("d", "default"), arg)
        async for result in self.llm_default(event, " ".join(argv)):
            yield result

    # ---------- /llmm fallback ----------

    @llmm.command("fallback")
    async def llm_fallback(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        tokens = _command_argv(event, "fallback", arg)
        raw_action = tokens[0].casefold() if tokens else ""
        params = tokens[1:]
        aliases = {
            "status": "list", "show": "list",
            "s": "list", "st": "list",
            "enable": "on", "disable": "off",
            "del": "rm", "remove": "rm", "delete": "rm",
            "latency": "test", "ping": "test", "speed": "test",
            "t": "test", "延迟": "test", "测速": "test",
            "c": "check",
            "cd": "cooldown",
            "mv": "move",
            "probe": "recover", "恢复": "recover", "探活": "recover",
        }
        action = aliases.get(raw_action, raw_action) or "list"

        write_actions = {
            "add", "rm", "move", "clear", "on", "off", "mode", "max", "cooldown", "recover",
        }
        if action in write_actions and not self._is_bot_admin(event):
            yield event.plain_result(
                "此操作仅管理员可用。查看配置请用 /llmm f。"
            )
            return

        store = get_store()

        if action == "list":
            yield event.plain_result(
                _render_fallback(store, event.unified_msg_origin)
            )
            return

        if action == "add":
            if not params:
                yield event.plain_result(
                    "用法：/llmm f add <目录序号|实例/模型|模型名>...\n"
                    "例：/llmm f add 2 3\n"
                    "目标与 /llmm u 相同，按给出顺序追加到池尾。"
                )
                return

            result = store.add_fallback_targets(params)
            lines: list[str] = []
            if result["added"]:
                lines.append(f"已加入 {len(result['added'])} 条备选：")
                for offset, item in enumerate(result["added"]):
                    position = result["start_index"] + offset
                    suffix = "（已停用，运行时跳过）" if item["disabled"] else ""
                    lines.append(
                        f"  {position}. {item['instance_id']}/{item['model']}{suffix}"
                    )
            if result["duplicates"]:
                lines.append(f"跳过重复：{', '.join(result['duplicates'])}")
            if result["not_found"]:
                lines.append(f"未找到：{', '.join(result['not_found'])}")
            if result["overflow"]:
                lines.append(
                    f"备选池已满（最多 20 条），未加入：{', '.join(result['overflow'])}"
                )
            if not lines:
                lines.append("没有可加入的条目。")
            lines.append("")
            lines.append(_render_fallback(store, event.unified_msg_origin))
            if result["added"] and not result["enabled"]:
                lines.append("")
                lines.append("提示：故障转移尚未开启，执行 /llmm f on 生效。")
            yield event.plain_result("\n".join(lines))
            return

        if action == "rm":
            if not params:
                yield event.plain_result(
                    "用法：/llmm f rm <池序号...>\n"
                    "例：/llmm f rm 2\n"
                    "例：/llmm f rm 1-3\n"
                    "池序号以 /llmm f 显示为准，不是 /llmm ls 的目录序号。"
                )
                return

            indexes, invalid = _parse_pool_indexes(params)
            lines = []
            if invalid:
                lines.append(f"无效池序号：{', '.join(invalid)}")
            if indexes:
                result = store.remove_fallback_indexes(indexes)
                if result["removed"]:
                    lines.append(f"已移除 {len(result['removed'])} 条：")
                    for item in result["removed"]:
                        lines.append(
                            f"  {item['index']}. "
                            f"{item['instance_id']}/{item['model']}"
                        )
                if result["invalid"]:
                    lines.append(
                        f"超出范围：{', '.join(str(i) for i in result['invalid'])}"
                    )
                if result["auto_disabled"]:
                    lines.append("备选池已空，故障转移已自动关闭。")
            if not lines:
                lines.append("没有移除任何条目。")
            lines.append("")
            lines.append(_render_fallback(store, event.unified_msg_origin))
            yield event.plain_result("\n".join(lines))
            return

        if action == "move":
            pool = store.fallback_config()["pool"]
            if len(params) != 2 or not all(p.isdigit() for p in params):
                yield event.plain_result(
                    "用法：/llmm f mv <池序号> <新位置>\n"
                    f"例：/llmm f mv 3 1（把第 3 条提到最前，当前 {len(pool)} 条）"
                )
                return
            index, new_index = int(params[0]), int(params[1])
            if not store.move_fallback(index, new_index):
                yield event.plain_result(
                    f"移动失败：池序号和新位置都需在 1..{len(pool)} 内。"
                )
                return
            note = (
                "顺带清除了该池的运行冷却与全局降级，下一次请求即按新顺序重试。"
                if index != new_index else ""
            )
            yield event.plain_result(
                f"已把第 {index} 条移动到第 {new_index} 位。"
                + (f"\n{note}" if note else "")
                + "\n\n"
                + _render_fallback(store, event.unified_msg_origin)
            )
            return

        if action == "clear":
            count = len(store.fallback_config()["pool"])
            if not params or params[0].casefold() not in ("confirm", "确认"):
                yield event.plain_result(
                    f"这会清空 {count} 条备选并关闭故障转移。\n"
                    "确认请执行：/llmm f clear confirm"
                )
                return
            cleared = store.clear_fallback()
            yield event.plain_result(
                f"已清空 {cleared} 条备选，故障转移已关闭。"
                if cleared else "备选池本来就是空的。"
            )
            return

        if action in ("on", "off"):
            fb = store.fallback_config()
            if action == "on":
                if fb["enabled"]:
                    yield event.plain_result(
                        "故障转移已经是开启状态。\n\n"
                        + _render_fallback(store, event.unified_msg_origin)
                    )
                    return
                if not store.set_fallback_enabled(True):
                    yield event.plain_result(
                        "备选池为空，无法开启。先 /llmm f add <目录序号> 添加。"
                    )
                    return
                lines = ["故障转移已开启。"]
                if not store.resolve_fallback_entries():
                    lines.append(
                        "注意：池内没有可解析的条目，运行时不会发生转移。"
                        "用 /llmm fc 查看。"
                    )
            else:
                if not fb["enabled"]:
                    yield event.plain_result(
                        "当前已是关闭状态。\n\n"
                        + _render_fallback(store, event.unified_msg_origin)
                    )
                    return
                store.set_fallback_enabled(False)
                lines = ["故障转移已关闭，备选池保留。"]
            lines.append("")
            lines.append(_render_fallback(store, event.unified_msg_origin))
            yield event.plain_result("\n".join(lines))
            return

        if action == "mode":
            fb = store.fallback_config()
            if not params:
                yield event.plain_result(
                    f"当前模式：{fb['mode']}\n"
                    "  transient：每轮先试主模型，失败才临时降级（推荐）\n"
                    "  sticky：主模型失败时全局降级到备选池首个可用模型，\n"
                    "          主模型冷却结束后自动回到主模型\n"
                    "用法：/llmm f mode transient|sticky"
                )
                return
            mode = params[0].casefold()
            if mode not in ("transient", "sticky"):
                yield event.plain_result("模式只能是 transient 或 sticky。")
                return
            store.set_fallback_mode(mode)
            if mode == "sticky":
                yield event.plain_result(
                    "已切换为 sticky：主模型失败时全局降级到备选池首个可用模型，"
                    "后续备选依次顶替；主模型冷却结束后自动回到主模型。"
                    "手动 /llmm u -c 的会话不受影响。"
                )
            else:
                yield event.plain_result(
                    "已切换为 transient：每轮都会先尝试主模型，失败才临时降级，"
                    "不改变当前选择。"
                )
            return

        if action == "max":
            fb = store.fallback_config()
            if not params:
                yield event.plain_result(
                    f"当前尝试上限：{fb['max_attempts']} 次（含主模型）。\n"
                    "用法：/llmm f max 2-5"
                )
                return
            try:
                value = int(params[0])
            except ValueError:
                yield event.plain_result("上限必须是 2-5 的整数。")
                return
            if not store.set_fallback_max(value):
                yield event.plain_result("上限需在 2-5 之间（1 次等于关闭备选，请用 off）。")
                return
            yield event.plain_result(
                f"尝试上限已设为 {value} 次（含主模型，即最多再试 {value - 1} 个备选）。"
            )
            return

        if action == "cooldown":
            fb = store.fallback_config()
            if not params:
                yield event.plain_result(
                    f"当前冷却：{fb['cooldown_seconds']} 秒。\n"
                    "用法：/llmm f cd 0-3600（0 表示关闭冷却）"
                )
                return
            try:
                value = int(params[0])
            except ValueError:
                yield event.plain_result("冷却必须是 0-3600 的整数秒。")
                return
            if not store.set_fallback_cooldown(value):
                yield event.plain_result("冷却需在 0-3600 秒之间。")
                return
            warning = ""
            if value == 0 and fb["mode"] == "sticky":
                warning = (
                    "\n注意：sticky 模式下 0 秒冷却意味着每轮都会先探测主模型；"
                    "主模型故障时每条消息都要等一次超时才切换。"
                    "建议保留至少 30 秒，或改用 /llmm f mode transient。"
                )
            yield event.plain_result(
                f"冷却已设为 {value} 秒。"
                + ("（已关闭冷却）" if value == 0 else "")
                + warning
            )
            return

        if action == "check":
            statuses = store.fallback_status()
            if not statuses:
                yield event.plain_result(
                    "备选池为空。用 /llmm f add <目录序号> 添加。"
                )
                return
            lines = ["备选池检查（未调用模型）："]
            ok = disabled = missing = 0
            for item in statuses:
                num = f" [{item['num']}]" if item["num"] is not None else ""
                if item["status"] == "missing":
                    missing += 1
                    state = "失效：实例或模型已删除"
                elif item["status"] == "disabled":
                    disabled += 1
                    state = "停用：运行时跳过"
                else:
                    ok += 1
                    state = "可解析" + _modality_mark(item["modalities"])
                    if item["cooldown"] > 0:
                        state += f"，冷却中 {item['cooldown']}s"
                lines.append(
                    f"  {item['index']}. {item['instance_id']}/{item['model']}"
                    f"{num}  {state}"
                )
            lines.append(
                f"—— 可解析 {ok} 条 / 停用 {disabled} 条 / 失效 {missing} 条 ——"
            )
            yield event.plain_result("\n".join(lines))
            return

        if action == "test":
            default = store.resolve(umo=None)
            if default is None:
                yield event.plain_result("尚未配置任何可用模型。")
                return

            main_num = None
            for catalog_item in store.build_catalog():
                if (
                    catalog_item["instance_id"] == default["instance"]["id"]
                    and catalog_item["model"] == default["model_name"]
                ):
                    main_num = catalog_item["num"]
                    break
            targets = [{
                "role": "主",
                "num": main_num,
                "instance_id": default["instance"]["id"],
                "model": default["model_name"],
                "source_id": (default.get("source") or {}).get("id", ""),
                "disabled": False,
            }]

            statuses = store.fallback_status()
            seen = {(default["instance"]["id"], default["model_name"])}
            skipped = 0
            for status in statuses:
                if status["status"] != "ok":
                    skipped += 1
                    continue
                key = (status["instance_id"], status["model"])
                if key in seen:
                    continue
                seen.add(key)
                targets.append({
                    "role": f"备{status['index']}",
                    "num": status["num"],
                    "instance_id": status["instance_id"],
                    "model": status["model"],
                    "source_id": status["source_id"],
                    "disabled": False,
                })

            raw_results = await asyncio.gather(
                *[self._test_one_model(store, item) for item in targets],
                return_exceptions=True,
            )
            results = []
            for i, result in enumerate(raw_results):
                if isinstance(result, Exception):
                    src = store.find_source(targets[i].get("source_id", ""))
                    results.append((targets[i], False, 0.0, _sanitize_error_text(result, src)))
                else:
                    results.append(result)

            lines = [f"故障转移延迟测试（并行 {len(results)} 条）："]
            success_count = 0
            for item, success, latency, error in results:
                num = f"[{item['num']}] " if item.get("num") is not None else ""
                label = (
                    f"{num}{item['instance_id']}/{item['model']}"
                    f"（{item['role']}）"
                )
                if success:
                    success_count += 1
                    lines.append(f"  ✅ {label}  {latency:.0f} ms")
                else:
                    lines.append(f"  ❌ {label}  失败：{error}")
            lines.append(f"—— {success_count}/{len(results)} 成功 ——")
            if skipped:
                lines.append(
                    f"已跳过 {skipped} 条失效/停用备选（/llmm fc 查看）"
                )
            yield event.plain_result("\n".join(lines))
            return

        if action == "recover":
            default = store.resolve(umo=None)
            if default is None:
                yield event.plain_result("尚未配置任何可用模型。")
                return
            main_num = None
            for catalog_item in store.build_catalog():
                if (
                    catalog_item["instance_id"] == default["instance"]["id"]
                    and catalog_item["model"] == default["model_name"]
                ):
                    main_num = catalog_item["num"]
                    break
            item = {
                "num": main_num,
                "instance_id": default["instance"]["id"],
                "model": default["model_name"],
                "source_id": (default.get("source") or {}).get("id", ""),
                "disabled": False,
            }
            _, success, latency, error = await self._test_one_model(store, item)
            num_badge = f"[{main_num}] " if main_num is not None else ""
            label = f"{num_badge}{item['instance_id']}/{item['model']}"
            if success:
                store.clear_cooldown(
                    item["instance_id"], item["model"], item["source_id"]
                )
                had_degraded = store.clear_degraded()
                suffix = "已解除全局降级，恢复为主模型。" if had_degraded else "已清除冷却，当前正常使用主模型。"
                yield event.plain_result(
                    f"✅ 主模型 {label} 探活正常（{latency:.0f} ms），{suffix}"
                )
            else:
                yield event.plain_result(
                    f"❌ 主模型 {label} 仍不可用（{error}），保持当前状态不变。"
                )
            return

        yield event.plain_result(_fallback_usage())

    # ---------- /llmm f | ft | fc（/llmm fallback 短名）----------

    @llmm.command("f")
    async def llm_f(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("f", "fallback"), arg)
        async for result in self.llm_fallback(event, " ".join(argv)):
            yield result

    @llmm.command("ft")
    async def llm_ft(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("ft",), arg)
        async for result in self.llm_fallback(event, " ".join(["test", *argv])):
            yield result

    @llmm.command("fc")
    async def llm_fc(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("fc",), arg)
        async for result in self.llm_fallback(event, " ".join(["check", *argv])):
            yield result

    # ---------- /llmm add ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("add")
    async def llm_add(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        tokens = _command_argv(event, "add", arg)
        if len(tokens) < 3:
            yield event.plain_result(
                "用法：/llmm add <站名> <base_url> <key> [类型]\n"
                "例：/llmm add DeepSeek https://api.deepseek.com/v1 sk-xxx\n"
                "类型默认 openai_chat_completion（Anthropic/Gemini 等可显式指定）。"
            )
            return

        site, api_base, key = tokens[0], tokens[1], tokens[2]
        stype = tokens[3] if len(tokens) > 3 else "openai_chat_completion"
        store = get_store()
        try:
            src = store.add_source(site, api_base, key, stype=stype)
        except ValueError as e:
            yield event.plain_result(f"添加失败：{e}")
            return

        yield event.plain_result(
            f"已添加后端源：{src['site']}（id={src['id']}）\n"
            f"  Base URL：{src['api_base']}\n"
            "下一步：/llmm group add <站名> <分组名> [模型...] 建立分组。"
        )

    # ---------- /llmm import ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("import")
    async def llm_import(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        store = get_store()
        plugin_data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        # 候选路径：AstrBot 数据目录下的 cmd_config.json
        candidates = [
            plugin_data_dir.parent.parent / "cmd_config.json",
            Path("/AstrBot/data/cmd_config.json"),
            Path.home() / "data" / "cmd_config.json",
        ]
        config_path = None
        for c in candidates:
            if c.exists():
                config_path = c
                break

        if config_path is None:
            yield event.plain_result(
                "未找到 cmd_config.json。已尝试路径：\n"
                + "\n".join(f"  {c}" for c in candidates)
                + "\n请确认 AstrBot 数据目录结构，或手动用 /llmm add 添加。"
            )
            return

        try:
            with open(config_path, "r", encoding="utf-8-sig") as f:
                config = json.load(f)
        except Exception as e:
            yield event.plain_result(f"读取 cmd_config.json 失败：{e}")
            return

        result = store.import_from_astrbot_config(config)
        lines = [
            f"已从系统配置导入（{config_path.name}）：",
            f"  新增源：{result['imported_sources']} 个",
            f"  新增分组：{result['imported_instances']} 个",
            f"  新增模型：{result['imported_models']} 个",
            f"  当前总计：{result['total_sources']} 个源 / {result['total_models']} 个模型",
        ]
        if result["skipped"]:
            lines.append(f"  跳过（非聊天模型/无 provider_source_id）：{', '.join(result['skipped'])}")

        # 自动保留原默认模型的提示
        if result.get("auto_default_set"):
            lines.append(f"  ✅ 已自动保留原默认模型：{result['original_default']}")
        elif result.get("original_default"):
            lines.append(
                f"  ⚠️ 原默认模型 {result['original_default']} 未在目录中匹配到，"
                "请用 /llmm d <序号> 手动设置。"
            )
        else:
            lines.append(
                "  ⚠️ 未检测到原默认模型（default_provider_id / agent_runner 均为空），"
                "当前用兜底模型，建议 /llmm d <序号> 设置。"
            )

        lines.append("\n用 /llmm ls 查看，/llmm u <序号> 切换。")
        yield event.plain_result("\n".join(lines))

    # ---------- /llmm resync ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("resync")
    async def llm_resync(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        store = get_store()
        plugin_data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        candidates = [
            plugin_data_dir.parent.parent / "cmd_config.json",
            Path("/AstrBot/data/cmd_config.json"),
            Path.home() / "data" / "cmd_config.json",
        ]
        config_path = None
        for c in candidates:
            if c.exists():
                config_path = c
                break

        if config_path is None:
            yield event.plain_result(
                "未找到 cmd_config.json。已尝试路径：\n"
                + "\n".join(f"  {c}" for c in candidates)
            )
            return

        try:
            with open(config_path, "r", encoding="utf-8-sig") as f:
                config = json.load(f)
        except Exception as e:
            yield event.plain_result(f"读取 cmd_config.json 失败：{e}")
            return

        result = store.resync_from_astrbot_config(config)
        lines = [
            f"已从系统配置完全重建（{config_path.name}）：",
            f"  重建前：{result['old_sources']} 个源 / {result['old_models']} 个模型",
            f"  重建后：{result['new_sources']} 个源 / {result['new_models']} 个模型",
        ]
        if result["default_preserved"]:
            lines.append("  ✅ 全局默认模型已保留")
        else:
            lines.append(
                "  ⚠️ 原全局默认模型已不存在，已清空（用 /llmm d <序号> 重新设置）"
            )
        if result["overrides_cleaned"]:
            lines.append(f"  已清理 {result['overrides_cleaned']} 个无效会话切换")
        if result["skipped"]:
            lines.append(f"  跳过（非聊天模型）：{', '.join(result['skipped'])}")
        if result.get("backup_file"):
            lines.append(f"  原配置已备份为：{result['backup_file']}")
        lines.append("\n用 /llmm ls 查看最新配置。")
        yield event.plain_result("\n".join(lines))

    # ---------- /llmm group ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("group")
    async def llm_group(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        tokens = _command_argv(event, "group", arg)
        store = get_store()
        if not tokens:
            yield event.plain_result(
                "子命令：add / rm / enable / disable\n"
                "例：/llmm group add DeepSeek 推理 deepseek-reasoner"
            )
            return

        sub = tokens[0].lower()

        if sub == "add":
            if len(tokens) < 3:
                yield event.plain_result("用法：/llmm group add <站名> <分组名> [模型...]")
                return
            try:
                inst = store.add_instance(tokens[1], tokens[2], tokens[3:])
            except ValueError as e:
                yield event.plain_result(f"添加失败：{e}")
                return
            added = len(inst.get("models", []))
            extra = f"，已挂载 {added} 个模型" if added else ""
            yield event.plain_result(
                f"已创建分组实例：{inst['id']}{extra}\n"
                "后续可用 /llmm model add <实例id> <模型id>... 继续挂载模型。"
            )
            return

        if sub == "rm":
            if len(tokens) < 2:
                yield event.plain_result("用法：/llmm group rm <实例id>")
                return
            ok = store.remove_instance(tokens[1])
            yield event.plain_result(f"已删除实例 {tokens[1]}。" if ok else f"未找到实例 {tokens[1]}。")
            return

        if sub in ("enable", "disable"):
            if len(tokens) < 2:
                yield event.plain_result(f"用法：/llmm group {sub} <实例id>")
                return
            ok = store.set_instance_enabled(tokens[1], sub == "enable")
            yield event.plain_result(
                f"实例 {tokens[1]} 已{'启用' if sub == 'enable' else '停用'}。"
                if ok else f"未找到实例 {tokens[1]}。"
            )
            return

        yield event.plain_result(f"未知子命令 {sub!r}。支持：add / rm / enable / disable")

    # ---------- /llmm model ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("model")
    async def llm_model(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        tokens = _command_argv(event, "model", arg)
        store = get_store()
        if not tokens:
            yield event.plain_result(
                "子命令：add / rm\n例：/llmm model add deepseek_推理 deepseek-reasoner"
            )
            return

        sub = tokens[0].lower()
        if len(tokens) < 3:
            yield event.plain_result(f"用法：/llmm model {sub} <实例id> <模型id>...")
            return

        inst_id, models = tokens[1], tokens[2:]
        try:
            if sub == "add":
                n = store.add_models(inst_id, models)
                yield event.plain_result(
                    f"实例 {inst_id} 新增 {n} 个模型：{' '.join(models)}。" if n
                    else f"模型已全部存在或未新增（实例 {inst_id}）。"
                )
            elif sub == "rm":
                n = store.remove_models(inst_id, models)
                yield event.plain_result(
                    f"实例 {inst_id} 移除 {n} 个模型。" if n
                    else f"未找到可移除的模型（实例 {inst_id}）。"
                )
            else:
                yield event.plain_result(f"未知子命令 {sub!r}。支持：add / rm")
        except ValueError as e:
            yield event.plain_result(f"操作失败：{e}")

    # ---------- /llmm enable / disable ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("enable")
    async def llm_enable(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return
        target = " ".join(_command_argv(event, "enable", arg)).strip()
        if not target:
            yield event.plain_result("用法：/llmm enable <实例id>")
            return
        store = get_store()
        ok = store.set_instance_enabled(target, True)
        yield event.plain_result(f"已启用 {target}。" if ok else f"未找到实例 {target}。")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("disable")
    async def llm_disable(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return
        target = " ".join(_command_argv(event, "disable", arg)).strip()
        if not target:
            yield event.plain_result("用法：/llmm disable <实例id>")
            return
        store = get_store()
        ok = store.set_instance_enabled(target, False)
        yield event.plain_result(f"已停用 {target}。" if ok else f"未找到实例 {target}。")

    # ---------- /llmm rm ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @llmm.command("rm")
    async def llm_rm(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        tokens = _command_argv(event, "rm", arg)
        if not tokens:
            yield event.plain_result(
                "用法：\n"
                "  /llmm rm source <站名|源id>   删除一级源（含所有分组和模型）\n"
                "  /llmm rm instance <实例id>     删除实例\n"
                "  /llmm rm model <实例id> <模型id>  删除模型\n"
                "注意：删除后立即生效，用 /llmm ls 查看。"
            )
            return

        sub = tokens[0].lower()
        store = get_store()

        if sub == "source":
            if len(tokens) < 2:
                yield event.plain_result("用法：/llmm rm source <站名|源id>")
                return
            target = tokens[1]
            ok = store.remove_source(target)
            if ok:
                yield event.plain_result(
                    f"已删除一级源 {target}（含其下所有分组和模型）。\n"
                    "用 /llmm ls 查看最新配置。"
                )
            else:
                yield event.plain_result(f"未找到一级源 {target}（用 /llmm ls 查看站名/源id）。")
            return

        if sub == "instance":
            if len(tokens) < 2:
                yield event.plain_result("用法：/llmm rm instance <实例id>")
                return
            ok = store.remove_instance(tokens[1])
            yield event.plain_result(f"已删除实例 {tokens[1]}。" if ok else f"未找到实例 {tokens[1]}。")
            return

        if sub == "model":
            if len(tokens) < 3:
                yield event.plain_result("用法：/llmm rm model <实例id> <模型id>")
                return
            n = store.remove_models(tokens[1], tokens[2:])
            yield event.plain_result(
                f"实例 {tokens[1]} 移除 {n} 个模型。" if n
                else f"未找到可移除的模型（实例 {tokens[1]}）。"
            )
            return

        yield event.plain_result(f"未知子命令 {sub!r}。支持：source / instance / model")

    # ---------- /llmm stats ----------

    @llmm.command("stats")
    async def llm_stats(self, event: AstrMessageEvent, arg: str = ""):
        """查看各模型 Token 消耗排行。

        参数：
          （无）  默认最近 7 天
          1d     最近 1 天
          7d     最近 7 天
          30d    最近 30 天
          all    全部历史（受 30 天保留期限制）
        """
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        store = get_store()

        # 解析时间范围参数
        range_tokens = _command_argv(event, "stats", arg)
        arg_lower = (range_tokens[0] if range_tokens else "").lower()
        days_map = {
            "1d": 1, "1": 1, "day": 1, "today": 1,
            "7d": 7, "7": 7, "week": 7,
            "30d": 30, "30": 30, "month": 30,
            "all": None, "total": None, "全部": None,
        }
        days = days_map.get(arg_lower, 7)  # 默认 7 天

        range_text = "全部历史" if days is None else f"最近 {days} 天"
        items = store.stats.aggregate(days)

        if not items:
            yield event.plain_result(
                f"📊 {range_text} 暂无 Token 消耗记录。\n"
                "（统计功能刚启用，需要一些对话后才会有数据；"
                "流式对话在提供商返回 usage 时才会记录）"
            )
            return

        total_calls = sum(i["calls"] for i in items)
        total_tokens = sum(i["total_tokens"] for i in items)
        fallback_calls = store.stats.fallback_calls(days)

        lines = [
            f"📊 {range_text} 模型 Token 消耗排行",
            "━" * 30,
        ]

        for idx, item in enumerate(items, 1):
            model = item["model"]
            instance = item["instance"]
            calls = item["calls"]
            prompt = item["prompt_tokens"]
            completion = item["completion_tokens"]
            total = item["total_tokens"]

            lines.append(f"{idx}. {model}（{instance}）")
            lines.append(f"   总 Token: {total:,} | 调用: {calls} 次")
            lines.append(f"   输入: {prompt:,} | 输出: {completion:,}")
            if idx < len(items):
                lines.append("")

        lines.append("━" * 30)
        lines.append(f"合计: {total_tokens:,} Token | {total_calls} 次调用")
        if fallback_calls:
            lines.append(f"其中降级响应: {fallback_calls} 次")
        lines.append("")
        lines.append("提示: /llmm st 1d | 7d | 30d | all  切换时间范围")
        lines.append("（流式对话需提供商返回 usage 才会记录）")

        yield event.plain_result("\n".join(lines))

    # ---------- /llmm st（/llmm stats 短名）----------

    @llmm.command("st")
    async def llm_st(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("st", "stats"), arg)
        async for result in self.llm_stats(event, " ".join(argv)):
            yield result

    # ---------- /llmm test ----------

    async def _test_one_model(self, store: Store, item: dict) -> tuple:
        """测试单个模型连通性与延迟。
        返回 (item, success: bool, latency_ms: float, error_msg: str | None)
        所有异常均内部捕获，确保不会向上抛出影响批量测试。
        """
        source = store.find_source(item["source_id"])
        inst = store.find_instance(item["instance_id"])
        if source is None or inst is None or item.get("disabled", False):
            return (item, False, 0.0, "源或实例被停用")

        try:
            from .manager_provider import LLMManagerProvider

            provider = LLMManagerProvider({"model": item["model"], "type": "llm_manager"}, {})
            backend = provider._backend_for(source)
            provider._apply_model_to_backend(backend, item["model"])

            start = time.time()
            await asyncio.wait_for(backend.test(), timeout=60)
            cost = (time.time() - start) * 1000
            return (item, True, cost, None)
        except Exception as e:
            return (item, False, 0.0, _sanitize_error_text(e, source))

    @llmm.command("test")
    async def llm_test(
        self,
        event: AstrMessageEvent,
        arg: str = "",
        _p1: str = "",
        _p2: str = "",
        _p3: str = "",
        _p4: str = "",
        _p5: str = "",
        _p6: str = "",
        _p7: str = "",
        _p8: str = "",
        _p9: str = "",
    ):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        store = get_store()
        # 兼容 AstrBot 两种参数传递方式：
        # 方式一：arg 包含全部文本（"30 31 36"），其余 _p* 为空
        # 方式二：arg 只含第一个（"30"），其余拆分到 _p1="31", _p2="36"
        fallback = " ".join(
            part for part in (arg, _p1, _p2, _p3, _p4, _p5, _p6, _p7, _p8, _p9) if part
        )
        tokens = _command_argv(event, "test", fallback)
        logger.debug("[LLM Manager] /llmm test 参数解析 | tokens=%r", tokens)

        if len(tokens) > 10:
            yield event.plain_result(
                f"一次最多测试 10 个模型（当前 {len(tokens)} 个），请分批执行。"
            )
            return

        # 不带参数：测试当前正在使用的模型
        if not tokens:
            routed = store.resolve(umo=event.unified_msg_origin)
            if routed is None:
                yield event.plain_result("尚未配置任何可用模型。")
                return
            # 从目录中找到当前模型的真实序号
            cur_num = "?"
            for c in store.build_catalog():
                if c["instance_id"] == routed["instance"]["id"] and c["model"] == routed["model_name"]:
                    cur_num = c["num"]
                    break
            item = {
                "num": cur_num,
                "model": routed["model_name"],
                "instance_id": routed["instance"]["id"],
                "source_id": routed["source"]["id"],
                "modalities": routed["model_entry"].get("modalities", []),
                "disabled": False,
            }
            _, success, latency, error = await self._test_one_model(store, item)
            if success:
                yield event.plain_result(
                    f"当前使用：[{cur_num}] {item['model']}（{item['instance_id']}）\n"
                    f"✅ 连通正常，耗时 {latency:.0f} ms"
                )
            else:
                yield event.plain_result(
                    f"当前使用：[{cur_num}] {item['model']}（{item['instance_id']}）\n"
                    f"❌ 测试失败：{error}"
                )
            return

        # 带一个或多个参数：逐个解析并并行测试
        items = []
        not_found = []
        for target in tokens:
            item = store.find_in_catalog(target)
            if item is None:
                not_found.append(target)
            else:
                items.append(item)

        if not items:
            yield event.plain_result(
                f"未找到任何目标：{', '.join(not_found)}\n"
                "用法：/llmm t <序号|模型id|实例id>...（/llmm ls 查看序号）"
            )
            return

        # 并行测试所有模型（return_exceptions 确保单个异常不中断整体）
        raw_results = await asyncio.gather(
            *[self._test_one_model(store, item) for item in items],
            return_exceptions=True,
        )
        # 归一化结果：gather 返回的异常对象转成 (item, False, 0, error_msg)
        results = []
        for i, r in enumerate(raw_results):
            if isinstance(r, Exception):
                src = store.find_source(items[i].get("source_id", ""))
                results.append((items[i], False, 0.0, _sanitize_error_text(r, src)))
            else:
                results.append(r)

        # 汇总输出
        lines = []
        success_count = 0
        for item, success, latency, error in results:
            if success:
                success_count += 1
                lines.append(f"✅ [{item['num']}] {item['model']}（{item['instance_id']}） {latency:.0f} ms")
            else:
                lines.append(f"❌ [{item['num']}] {item['model']}（{item['instance_id']}） 失败：{error}")
        if not_found:
            lines.append(f"⚠️ 未找到：{', '.join(not_found)}")
        lines.append(f"—— {success_count}/{len(results)} 成功 ——")
        yield event.plain_result("\n".join(lines))

    # ---------- /llmm t（/llmm test 短名）----------

    @llmm.command("t")
    async def llm_t(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("t", "test"), arg)
        async for result in self.llm_test(event, " ".join(argv)):
            yield result

    # ---------- /llmm help ----------

    @llmm.command("help")
    async def llm_help(self, event: AstrMessageEvent, arg: str = ""):
        deny = self._deny_if_not_admin(event)
        if deny is not None:
            yield deny
            return

        argv = _command_argv(event, "help", arg)
        topic = argv[0].casefold() if argv else ""
        if topic in ("full", "all", "全部"):
            yield event.plain_result(_full_help())
            return
        if topic in ("fb", "fallback", "故障转移", "转移"):
            yield event.plain_result(_fallback_usage())
            return
        if topic in ("setup", "admin", "管理", "配置"):
            yield event.plain_result(_setup_help())
            return
        yield event.plain_result(_short_help())

    # ---------- /llmm h（/llmm help 短名）----------

    @llmm.command("h")
    async def llm_h(self, event: AstrMessageEvent, arg: str = ""):
        argv = _alias_argv(event, ("h", "help"), arg)
        async for result in self.llm_help(event, " ".join(argv)):
            yield result

    # ---------- LLM 自然语言工具 ----------

    async def _send_tool_image(self, event: AstrMessageEvent, img_path: str) -> bool:
        """在 LLM 工具执行期间将生成的卡片图片直接发送到当前会话。"""
        from astrbot.core.message.message_event_result import MessageChain

        chain = MessageChain().file_image(img_path)
        send_fn = getattr(event, "send", None)
        if callable(send_fn):
            try:
                await send_fn(chain)
                return True
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[LLM Manager] 工具卡片经 event.send 发送失败，尝试回退 context.send_message：%s: %s",
                    type(e).__name__,
                    e,
                )
        umo = getattr(event, "unified_msg_origin", "")
        ctx_send = getattr(self.context, "send_message", None)
        if umo and callable(ctx_send):
            try:
                await ctx_send(umo, chain)
                return True
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[LLM Manager] 工具卡片经 context.send_message 发送失败：%s: %s",
                    type(e).__name__,
                    e,
                )
        return False

    async def _tool_run_list(
        self,
        event: AstrMessageEvent,
        store: Store,
        args: list[str],
        *,
        send_image: bool = False,
    ) -> str:
        umo = getattr(event, "unified_msg_origin", "")
        text_only = "-t" in args
        kw = " ".join(t for t in args if t != "-t").strip()

        if text_only:
            lines = [_render_tree(store, umo)]
            if kw:
                lines = [
                    ln for ln in lines[0].split("\n")
                    if kw.lower() in ln.lower() or ln.startswith("🔗") or ln.startswith("——")
                ]
                if len(lines) <= 2:
                    return f"未匹配到含 {kw!r} 的后端/实例/模型。"
            return _truncate_tool_text("\n".join(lines))

        if kw:
            return await self._tool_run_search(
                event, store, [kw], send_image=send_image
            )

        catalog = store.build_catalog()
        routed = store.resolve(umo=umo)
        cur_line = "当前生效：（未配置可用模型）"
        if routed:
            cur_inst = routed["instance"]["id"]
            cur_model = routed["model_name"]
            cur_num = None
            for item in catalog:
                if item["instance_id"] == cur_inst and item["model"] == cur_model:
                    cur_num = item["num"]
                    break
            badge = f"[{cur_num}] " if cur_num is not None else ""
            cur_line = f"当前生效：{badge}{cur_model}（{cur_inst}）"

        if not send_image:
            lines = [
                f"共 {len(store.sources())} 个源 / {len(catalog)} 个模型（静默查询，未发送图片）。",
                cur_line,
            ]
            for item in catalog[:_TOOL_MAX_SILENT_LINES]:
                dis = "（停用）" if item["disabled"] else ""
                lines.append(
                    f"[{item['num']}] {item['model']}（{item['instance_id']}）{dis}"
                )
            if len(catalog) > _TOOL_MAX_SILENT_LINES:
                lines.append(
                    f"... 其余 {len(catalog) - _TOOL_MAX_SILENT_LINES} 条已省略，请用 search <关键词> 精准查找，"
                    "或以 send_image=true 调用 list 发送完整卡片图片。"
                )
            return "\n".join(lines)

        sent_image = False
        img_error = ""
        if render_catalog_image is not None:
            img_path = None
            try:
                img_path = render_catalog_image(store, umo)
                sent_image = await self._send_tool_image(event, img_path)
                if not sent_image:
                    img_error = "会话发送图片接口不可用或发送失败"
            except Exception as e:  # noqa: BLE001
                img_error = f"{type(e).__name__}: {e}"
                logger.warning("[LLM Manager] 工具渲染列表图片失败，回退纯文本：%s", img_error)
            finally:
                if img_path:
                    try:
                        os.unlink(img_path)
                    except OSError:
                        pass
        else:
            img_error = "Pillow/renderer 不可用"

        if not sent_image:
            return (
                f"模型列表图片发送失败（{img_error}），以下为纯文本摘要：\n"
                + _truncate_tool_text(_render_tree(store, umo))
            )

        lines = [
            f"模型列表卡片图片已直接发送到当前会话（共 {len(store.sources())} 个源 / {len(catalog)} 个模型）。",
            cur_line,
        ]
        if 0 < len(catalog) <= _TOOL_MAX_LIST_INLINE:
            for item in catalog:
                dis = "（停用）" if item["disabled"] else ""
                lines.append(
                    f"[{item['num']}] {item['model']}（{item['instance_id']}）{dis}"
                )
        lines.append(
            "提示：卡片图片已展示给用户，请简短告知即可，无需逐条复述完整列表；"
            "若需查找具体模型或提供商源的序号以执行切换/测速/备选操作，请调用 search <关键词>（send_image=false）。"
        )
        return "\n".join(lines)

    async def _tool_run_search(
        self,
        event: AstrMessageEvent,
        store: Store,
        args: list[str],
        *,
        send_image: bool = False,
    ) -> str:
        query = " ".join(args).strip()
        if not query:
            return (
                "用法：search <关键词...>（支持匹配模型名、提供商源 ID / 实例 ID、"
                "站名、接口地址，多关键词可跨字段组合，自动忽略连字符与下划线）"
            )
        items = store.search_models(query)
        if not items:
            return (
                f"未找到匹配 {query!r} 的模型或提供商源。"
                "可缩短关键词重试，或调用 list 查看全部模型。"
            )

        umo = getattr(event, "unified_msg_origin", "")
        routed = store.resolve(umo=umo)
        max_lines = _TOOL_MAX_SEARCH_LINES if send_image else _TOOL_MAX_SILENT_LINES
        summary_lines: list[str] = []
        for item in items[:max_lines]:
            status = "（停用）" if item["disabled"] else ""
            if (
                not item["disabled"]
                and routed
                and item["instance_id"] == routed["instance"]["id"]
                and item["model"] == routed["model_name"]
            ):
                status += " ● 使用中"
            summary_lines.append(
                f"[{item['num']}] {item['model']}（{item['instance_id']}）"
                f"{_modality_mark(item['modalities'])}{status}"
            )
        if len(items) > max_lines:
            tail_hint = (
                "完整结果见卡片图片。" if send_image
                else "可增加关键词进一步缩小范围。"
            )
            summary_lines.append(
                f"... 其余 {len(items) - max_lines} 条已省略，{tail_hint}"
            )

        if not send_image:
            return (
                f"搜索 {query!r} 共 {len(items)} 条匹配（静默查询，未发送图片）：\n"
                + "\n".join(summary_lines)
                + "\n可直接用上述 [序号] 执行 use / default / test / fallback；"
                "仅当用户明确要求查看卡片时再传 send_image=true。"
            )

        sent_image = False
        img_error = ""
        if render_catalog_image is not None:
            img_path = None
            try:
                img_path = render_catalog_image(store, umo, catalog=items)
                sent_image = await self._send_tool_image(event, img_path)
                if not sent_image:
                    img_error = "会话发送图片接口不可用或发送失败"
            except Exception as e:  # noqa: BLE001
                img_error = f"{type(e).__name__}: {e}"
                logger.warning("[LLM Manager] 工具渲染搜索图片失败，回退纯文本：%s", img_error)
            finally:
                if img_path:
                    try:
                        os.unlink(img_path)
                    except OSError:
                        pass
        else:
            img_error = "Pillow/renderer 不可用"

        if sent_image:
            return (
                f"搜索 {query!r} 共 {len(items)} 条匹配，结果卡片图片已直接发送到当前会话。\n"
                + "\n".join(summary_lines)
                + "\n提示：卡片图片已展示给用户，请简短回复即可，勿逐条复述完整列表。"
            )
        return (
            f"搜索 {query!r} 共 {len(items)} 条匹配"
            f"（卡片图片未发送：{img_error}，以下为纯文本结果）：\n"
            + "\n".join(summary_lines)
        )

    async def _run_tool_text_command(
        self,
        event: AstrMessageEvent,
        canonical: str,
        handler,
        args: list[str],
    ) -> str:
        arg_str = " ".join(args)
        synthetic = f"/llmm {canonical} {arg_str}".strip()
        proxy = _ToolEventProxy(event, synthetic)
        outputs: list[str] = []
        async for result in handler(proxy, arg_str):
            if result is not None:
                outputs.append(str(result))
        return "\n".join(outputs).strip() or "指令已执行，无输出。"

    def _tool_format_current_model(
        self, event: AstrMessageEvent, store: Store
    ) -> str:
        """供非管理员通过自然语言查询当前生效模型（不暴露内部 umo 与管理提示）。"""
        umo = getattr(event, "unified_msg_origin", "")
        routed = store.resolve(umo=umo)
        if routed is None:
            return "尚未配置可用模型。"
        override = store.get_conversation_override(umo)
        degraded = store.degraded_model() if override is None else None
        lines = [
            f"当前生效模型：{routed['model_name']}（{routed['instance']['id']}）",
        ]
        if override:
            lines.append("来源：当前会话独立切换")
        elif degraded:
            lines.append(
                f"当前处于故障转移降级状态，实际由备用模型 "
                f"{degraded['model']}（{degraded['instance_id']}）处理"
            )
        else:
            lines.append("来源：全局默认")
        return "\n".join(lines)

    async def _tool_test_current_model(
        self, event: AstrMessageEvent, store: Store
    ) -> str:
        """供非管理员通过自然语言测速当前生效模型（带轻量冷却防刷屏）。"""
        umo = getattr(event, "unified_msg_origin", "") or "__global__"
        cooldowns = getattr(self, "_public_test_last", None)
        if not isinstance(cooldowns, dict):
            cooldowns = {}
            self._public_test_last = cooldowns
        now = time.monotonic()
        last = cooldowns.get(umo)
        if last is not None and (now - last) < _PUBLIC_TEST_COOLDOWN_SECONDS:
            remain = max(1, int(_PUBLIC_TEST_COOLDOWN_SECONDS - (now - last) + 0.999))
            return f"刚刚已测速过当前模型，请 {remain} 秒后再试。"

        routed = store.resolve(umo=umo)
        if routed is None:
            return "尚未配置任何可用模型。"
        cooldowns[umo] = now

        cur_num = "?"
        for c in store.build_catalog():
            if (
                c["instance_id"] == routed["instance"]["id"]
                and c["model"] == routed["model_name"]
            ):
                cur_num = c["num"]
                break
        item = {
            "num": cur_num,
            "model": routed["model_name"],
            "instance_id": routed["instance"]["id"],
            "source_id": routed["source"]["id"],
            "modalities": routed["model_entry"].get("modalities", []),
            "disabled": False,
        }
        _, success, latency, error = await self._test_one_model(store, item)
        if success:
            return (
                f"当前使用：[{cur_num}] {item['model']}（{item['instance_id']}）\n"
                f"✅ 连通正常，耗时 {latency:.0f} ms"
            )
        return (
            f"当前使用：[{cur_num}] {item['model']}（{item['instance_id']}）\n"
            f"❌ 测试失败：{_public_test_error_summary(error)}"
        )

    @filter.llm_tool(name="llm_manager")
    async def llm_manager_tool(
        self,
        event: AstrMessageEvent,
        command: str = "",
        send_image: bool = False,
        **kwargs,
    ) -> str:
        """执行 LLM 供应商管理插件（/llmm）的日常管理指令。权限规则：查询当前模型（无参数的 use）与测速当前模型（无参数的 test）所有用户均可调用；其余全部指令（查看列表、搜索模型/源、切换模型、设置默认、指定模型测速、Token 统计、故障转移查看与调整等）仅机器人管理员可用。

        Args:
            command(string): 要执行的 /llmm 子命令及参数（可省去 /llmm 前缀）。所有人可用：use（无参数，查当前模型）、test（无参数，测速当前模型）。仅机器人管理员可用：list 或 ls [-t]（查看全部模型）；search 或 s <关键词...>（按模型名/提供商源ID/站名/接口地址模糊搜索并获取序号，自动忽略连字符与下划线）；use 或 u <序号|模型ID|实例ID|global> [-c]（切换模型或恢复默认）；default 或 d [目标]（查看或设置全局默认）；test 或 t <目标...>（测速指定模型，单次最多 10 个）；stats 或 st [1d|7d|30d|all]（Token 消耗排行）；fallback 或 f [on|off|add <目标...>|rm <池序号...>|mv <序号> <新位置>|mode transient|sticky|max 2-5|cd 0-3600|check|test|recover]（故障转移日常管理，禁止 clear）；fc；ft；help。禁止执行 add/rm/import/resync/group/model/enable/disable/fallback clear。
            send_image(boolean): 是否向聊天发送列表/搜索卡片图片。仅当用户明确要求查看或展示模型列表、搜索结果时传 true；若只是为了后续切换、测速或调整故障转移而内部查询序号，必须传 false（静默查文本，不向聊天发图刷屏）。非 list/search 指令忽略此参数。
        """
        if not self.config.get("enable_llm_tool", True):
            return (
                "自然语言指令工具已在插件配置中关闭（enable_llm_tool=false）。"
                "请直接使用 /llmm 指令。"
            )

        sub, args = _parse_tool_command(command)
        is_admin = self._is_bot_admin(event)
        is_public_action = not args and sub in ("use", "u", "test", "t")

        if not is_admin and not is_public_action:
            return (
                "权限不足：除查询当前模型（use）和测速当前模型（test）外，"
                "其余 LLM 管理指令仅机器人管理员可用。"
            )

        if not is_admin:
            logger.info("[LLM Manager] 自然语言公开工具执行：%s", sub)
            store = get_store()
            if sub in ("use", "u"):
                return self._tool_format_current_model(event, store)
            return await self._tool_test_current_model(event, store)

        if not sub:
            return (
                "请提供要执行的日常指令，例如：list、search <关键词>、use [序号] [-c]、"
                "default [序号]、test [序号...]、stats [7d]、fallback [on|off|add|rm|mv|mode|max|cd|check|test]。"
            )

        if sub in _TOOL_BLOCKED_COMMANDS:
            logger.info("[LLM Manager] 自然语言工具拒绝受限指令：%s", sub)
            return (
                f"出于安全考虑，自然语言工具不支持执行 {sub!r}（涉及密钥、增删配置或修改后端结构）。"
                "请管理员在聊天中手动发送对应的 /llmm 指令执行。"
            )

        if sub in ("fallback", "f") and args and args[0].lstrip("-").casefold() in ("clear", "清空"):
            logger.info("[LLM Manager] 自然语言工具拒绝受限指令：fallback clear")
            return (
                "出于安全考虑，自然语言工具不支持清空故障转移备选池（fallback clear）。"
                "请管理员在聊天中手动发送 /llmm f clear confirm 执行。"
            )

        want_image = _coerce_bool(send_image, default=False)
        logger.info(
            "[LLM Manager] 自然语言工具执行：%s%s (send_image=%s)",
            sub,
            f" {' '.join(args)}" if args else "",
            want_image,
        )

        store = get_store()
        if sub in ("list", "ls", "l"):
            return await self._tool_run_list(event, store, args, send_image=want_image)
        if sub in ("search", "s"):
            return await self._tool_run_search(event, store, args, send_image=want_image)

        dispatch = {
            "use": ("use", self.llm_use, args),
            "u": ("use", self.llm_use, args),
            "default": ("default", self.llm_default, args),
            "d": ("default", self.llm_default, args),
            "stats": ("stats", self.llm_stats, args),
            "st": ("stats", self.llm_stats, args),
            "test": ("test", self.llm_test, args),
            "t": ("test", self.llm_test, args),
            "fallback": ("fallback", self.llm_fallback, args),
            "f": ("fallback", self.llm_fallback, args),
            "ft": ("fallback", self.llm_fallback, ["test", *args]),
            "fc": ("fallback", self.llm_fallback, ["check", *args]),
            "help": ("help", self.llm_help, args),
            "h": ("help", self.llm_help, args),
        }
        entry = dispatch.get(sub)
        if entry is None:
            return (
                f"未知指令 {sub!r}。自然语言工具支持的日常指令："
                "list/ls、search/s、use/u、default/d、test/t、stats/st、"
                "fallback/f（不含 clear）、fc、ft、help。"
            )
        canonical, handler, mapped_args = entry
        return await self._run_tool_text_command(event, canonical, handler, mapped_args)
