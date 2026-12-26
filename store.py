"""LLM 供应商统一管理插件 —— 配置仓库与路由核心。

三级结构（与 AstrBot 原生 provider_sources / provider 两级配置对应）：
    一级：API Base URL（即一个 Source：base_url + api_key + 站名）
    二级：提供商源唯一 ID（自动生成为 站名_分组名）
    三级：具体模型 ID

本模块除 astrbot.api 的 logger 外只依赖标准库；单元测试在
tests/_astrbot_stub.py 中为无 astrbot 的环境注入 logger 替身后独立运行。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from astrbot.api import logger

from .stats import Stats

#: 未显式声明能力时，模型默认具备的能力
DEFAULT_MODALITIES = ["text", "tool_use"]

STORE_VERSION = 2

#: Store 对外 API 版本。主插件启动时据此判断内存里是否残留旧版 Store 类
#: （覆盖升级后只热重载入口模块，子模块不会被重新导入）。
STORE_API_VERSION = 1

#: 同一配置文件的进程内共享锁：热重载后可能同时存在多个 Store 实例，
#: 串行化读写，避免临时文件互相覆盖。
_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(path: Path) -> threading.RLock:
    key = os.path.normcase(os.path.abspath(str(path)))
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(key, threading.RLock())

#: 故障转移模式：transient 仅本次降级；sticky 写入全局降级，所有会话共用
FALLBACK_MODES = ("transient", "sticky")
MIN_FALLBACK_ATTEMPTS = 2
MAX_FALLBACK_ATTEMPTS = 5
MAX_FALLBACK_POOL = 20
#: 连续失败指数退避的冷却上限（秒，30 分钟）
MAX_BACKOFF_COOLDOWN_SECONDS = 1800
#: 遵循上游明确解封时间 / Retry-After 的冷却上限（秒，2 小时）
MAX_UPSTREAM_COOLDOWN_SECONDS = 7200
DEFAULT_FALLBACK_MAX_ATTEMPTS = 3
DEFAULT_FALLBACK_COOLDOWN = 120
MAX_FALLBACK_COOLDOWN = 3600


def _fallback_defaults() -> dict[str, Any]:
    return {
        "enabled": False,
        "mode": "sticky",
        "max_attempts": DEFAULT_FALLBACK_MAX_ATTEMPTS,
        "cooldown_seconds": DEFAULT_FALLBACK_COOLDOWN,
        "pool": [],
    }


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _normalize_fallback(raw: Any) -> dict[str, Any]:
    """清洗 fallback 配置，保证字段类型与取值范围安全。"""
    result = _fallback_defaults()
    if isinstance(raw, dict):
        result.update(raw)

    result["enabled"] = bool(result.get("enabled", False))
    mode = str(result.get("mode") or "sticky").strip().lower()
    result["mode"] = mode if mode in FALLBACK_MODES else "sticky"
    result["max_attempts"] = _clamp_int(
        result.get("max_attempts"),
        MIN_FALLBACK_ATTEMPTS,
        MAX_FALLBACK_ATTEMPTS,
        DEFAULT_FALLBACK_MAX_ATTEMPTS,
    )
    result["cooldown_seconds"] = _clamp_int(
        result.get("cooldown_seconds"),
        0,
        MAX_FALLBACK_COOLDOWN,
        DEFAULT_FALLBACK_COOLDOWN,
    )

    pool: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    raw_pool = result.get("pool")
    for entry in raw_pool if isinstance(raw_pool, list) else []:
        if not isinstance(entry, dict):
            continue
        instance_id = str(entry.get("instance_id") or "").strip()
        model = str(entry.get("model") or "").strip()
        key = (instance_id, model)
        if not instance_id or not model or key in seen:
            continue
        seen.add(key)
        pool.append({"instance_id": instance_id, "model": model})
        if len(pool) >= MAX_FALLBACK_POOL:
            break
    result["pool"] = pool
    return result


def sanitize_id(raw: str) -> str:
    """把任意文本清洗成可作为命令参数的 ID：保留中英文、数字、下划线、连字符。"""
    s = str(raw).strip()
    s = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", s)
    return s


def _normalize_models(models: list[str]) -> list[dict[str, Any]]:
    """把模型名列表规范化为模型条目（补充默认能力声明）。"""
    result: list[dict[str, Any]] = []
    for m in models:
        m = str(m).strip()
        if not m:
            continue
        result.append({"name": m, "modalities": list(DEFAULT_MODALITIES)})
    return result


class Store:
    """JSON 配置仓库：管理 sources -> instances -> models，并提供路由解析。

    线程安全（写操作加锁），读写采用原子替换（临时文件 + rename）。
    """

    #: 供主插件启动自检；旧版 Store 类没有这个属性
    STORE_API_VERSION = STORE_API_VERSION

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._path_lock = _path_lock(self.path)
        # 读取彻底失败时禁止写盘，避免用空配置覆盖现场
        self._load_failed = False
        self.data: dict[str, Any] = self._load()
        # 重名模型只在第一次命中时告警，避免每条请求刷日志
        self._warned_ambiguous: set[str] = set()
        # 记录载入时的文件状态，用于发现其他 Store 实例（或热重载前的旧实例）
        # 写盘后自动重载，避免指令侧与路由侧各自持有一份过期数据。
        self._file_state: tuple[int, int] | None = self._stat_state()
        # Token 消耗统计（与 backends.json 同目录的 stats.jsonl）
        self.stats = Stats(self.path.parent / "stats.json")
        # 运行时健康状态（进程内，不写盘）：故障转移冷却、退避计数与后台探活锁
        self._cooldown_lock = threading.Lock()
        self._model_cooldowns: dict[tuple[str, str], float] = {}
        self._source_cooldowns: dict[str, float] = {}
        self._model_fail_streaks: dict[tuple[str, str], int] = {}
        self._source_fail_streaks: dict[str, int] = {}
        self._probing_keys: set[tuple[str, str]] = set()

    # ---------- 基础 ----------

    def _stat_state(self) -> tuple[int, int] | None:
        """返回文件 (mtime_ns, size)；文件不存在时返回 None。"""
        try:
            st = self.path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def refresh_if_changed(self) -> bool:
        """磁盘文件被其他 Store 实例改写时重新载入，返回是否发生重载。

        插件热重载或 Provider 懒加载可能产生两个 Store 实例；指令侧的
        `use global` 若只清了内存和磁盘、路由侧却仍持有旧 override，
        就会出现“指令显示已恢复、实际还在用备用模型”的假象。
        """
        state = self._stat_state()
        if state is None or state == self._file_state:
            return False
        with self._lock, self._path_lock:
            state = self._stat_state()
            if state is None or state == self._file_state:
                return False
            old_pool = self._pool_signature()
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("配置根节点不是对象")
            except Exception as e:  # noqa: BLE001
                # 可能是其他实例正在写入，但不能重命名文件抢现场；
                # 记录本次状态，避免每次请求都刷日志。
                self._file_state = state
                logger.warning("[LLM Manager] 配置外部变更读取失败，暂用内存副本：%s", e)
                return False
            self.data = self._normalize_data(data)
            self._file_state = state
            # 外部调整了备选池顺序时，本实例内存里的旧冷却也应作废，
            # 否则新顺序仍会被旧冷却跳过（与 move_fallback 的语义一致）。
            if self._pool_signature() != old_pool:
                self._clear_pool_cooldowns()
                self.data["degraded"] = None
            return True

    def _pool_signature(self) -> list[tuple[str, str]]:
        """备选池顺序签名，用于发现外部调序。"""
        fb = self.data.get("fallback")
        pool = fb.get("pool") if isinstance(fb, dict) else []
        if not isinstance(pool, list):
            return []
        return [
            (str(entry.get("instance_id") or ""), str(entry.get("model") or ""))
            for entry in pool
            if isinstance(entry, dict)
        ]

    def _default(self) -> dict[str, Any]:
        return {
            "version": STORE_VERSION,
            "default_instance": "",
            "default_model": "",
            "sources": [],
            # umo -> {"instance_id": ..., "model": ...}（手动会话切换）
            "overrides": {},
            # sticky 模式下的全局降级目标（主模型冷却期间所有会话共用）
            "degraded": None,
            # 当前模型不可用时的顺序降级池
            "fallback": _fallback_defaults(),
        }

    def _normalize_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """合并默认字段并丢弃明显损坏的结构，避免缺字段导致 KeyError。"""
        merged = self._default()
        merged.update(data)
        if not isinstance(merged.get("sources"), list):
            merged["sources"] = []
        merged["sources"] = [
            src for src in merged["sources"] if isinstance(src, dict)
        ]
        for src in merged["sources"]:
            if not isinstance(src.get("instances"), list):
                src["instances"] = []
            src["instances"] = [
                inst for inst in src["instances"] if isinstance(inst, dict)
            ]
            for inst in src["instances"]:
                if not isinstance(inst.get("models"), list):
                    inst["models"] = []
                inst["models"] = [
                    m for m in inst["models"]
                    if isinstance(m, dict) and str(m.get("name", "")).strip()
                ]
        if not isinstance(merged.get("overrides"), dict):
            merged["overrides"] = {}
        # 旧版本的故障转移粘滞是按会话写入的，v3.0.8 起改为全局降级状态；
        # 这些旧记录会让人误以为“切不回主模型”，加载时直接丢弃。
        merged["overrides"] = {
            key: record
            for key, record in merged["overrides"].items()
            if not (isinstance(record, dict) and record.get("origin") == "fallback")
        }
        degraded = merged.get("degraded")
        if not (
            isinstance(degraded, dict)
            and str(degraded.get("instance_id") or "").strip()
            and str(degraded.get("model") or "").strip()
        ):
            merged["degraded"] = None
        for key in ("default_instance", "default_model"):
            if not isinstance(merged.get(key), str):
                merged[key] = ""
        merged["fallback"] = _normalize_fallback(merged.get("fallback"))
        merged["version"] = STORE_VERSION
        return merged

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._default()
        # 配置文件可能被杀毒软件或另一个实例短暂占用：先重试几次，
        # 只有确定内容损坏（JSON 解析失败）才备份改名，避免误伤现场。
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("配置根节点不是对象")
                return self._normalize_data(data)
            except OSError as e:
                last_error = e
                if attempt < 2:
                    time.sleep(0.05)
                    continue
                logger.error(
                    "[LLM Manager] 配置暂时无法读取，已使用空配置启动，"
                    "磁盘文件未被改动。请检查文件占用后重启：%s",
                    e,
                )
                self._load_failed = True
                return self._default()
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
                last_error = e
                if attempt < 2:
                    time.sleep(0.05)
                    continue
                break

        backup = self.path.with_name(
            f"{self.path.name}.corrupt-{int(time.time())}"
        )
        try:
            self.path.replace(backup)
            logger.warning(
                "[LLM Manager] 配置读取失败，已备份到 %s：%s", backup, last_error
            )
        except OSError:
            logger.warning(
                "[LLM Manager] 配置读取失败且无法备份：%s", last_error
            )
        return self._default()

    def save(self) -> None:
        """持久化（原子写）。"""
        if self._load_failed:
            logger.error(
                "[LLM Manager] 启动时配置读取失败，为避免覆盖磁盘现场，"
                "本次修改未写入。请检查文件占用并重启 AstrBot 后重试。"
            )
            return
        with self._lock, self._path_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # 唯一临时名：同目录下多个 Store 实例同时写也不会互相踩掉
            tmp = self.path.with_name(
                f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                tmp.write_text(
                    json.dumps(self.data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                tmp.replace(self.path)
            finally:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            # 记住自己写出的状态，避免下一次读取把自己刚写的文件当成外部变更
            self._file_state = self._stat_state()

    # ---------- 一级：Source（base_url + key）----------

    def sources(self) -> list[dict[str, Any]]:
        return self.data.setdefault("sources", [])

    def find_source(self, source_id: str) -> dict[str, Any] | None:
        for src in self.sources():
            if src.get("id") == source_id:
                return src
        return None

    def add_source(
        self,
        site: str,
        api_base: str,
        key: str | list[str],
        stype: str = "openai_chat_completion",
        timeout: int = 120,
        proxy: str = "",
        custom_headers: dict | None = None,
    ) -> dict[str, Any]:
        """新增一级源。同站同 base_url 复用；同站不同 base_url 则新增并加后缀。"""
        site = sanitize_id(site)
        api_base = str(api_base).strip().rstrip("/")
        if not site or not api_base:
            raise ValueError("站名与 API Base URL 均不能为空")

        keys = key if isinstance(key, list) else [str(key).strip()] if str(key).strip() else []
        existing = [s for s in self.sources() if s.get("site") == site]
        for src in existing:
            if src.get("api_base") == api_base:
                merged = list(dict.fromkeys((src.get("key") or []) + keys))
                src["key"] = merged
                self.save()
                return src

        base_id = sanitize_id(site)
        source_id = base_id
        n = 2
        while self.find_source(source_id):
            source_id = f"{base_id}-{n}"
            n += 1

        source = {
            "id": source_id,
            "site": site,
            "type": stype,
            "provider_type": "chat_completion",
            "api_base": api_base,
            "key": keys,
            "timeout": int(timeout),
            "proxy": proxy or "",
            "custom_headers": custom_headers or {},
            "enabled": True,
            "instances": [],
        }
        self.sources().append(source)
        self.save()
        return source

    def source_config(self, source: dict[str, Any]) -> dict[str, Any]:
        """把 Source 转为可实例化 AstrBot 内置 Provider 的配置（provider_sources 形态）。"""
        return {
            "id": source.get("id", ""),
            "type": source.get("type", "openai_chat_completion"),
            "provider": source.get("type", "openai_chat_completion"),
            "provider_type": "chat_completion",
            "key": list(source.get("key") or []),
            "api_base": source.get("api_base", ""),
            "timeout": int(source.get("timeout", 120)),
            "proxy": source.get("proxy", "") or "",
            "custom_headers": dict(source.get("custom_headers") or {}),
        }

    # ---------- 二级：Instance（站名_分组名）----------

    def instances(self) -> list[dict[str, Any]]:
        ret: list[dict[str, Any]] = []
        for src in self.sources():
            ret.extend(src.get("instances", []))
        return ret

    def find_instance(self, instance_id: str) -> dict[str, Any] | None:
        for inst in self.instances():
            if inst.get("id") == instance_id:
                return inst
        return None

    def _make_instance_id(self, site: str, group: str) -> str:
        """生成全局唯一的实例 ID：站名_分组名，撞名自动加 -2/-3。"""
        base = f"{sanitize_id(site)}_{sanitize_id(group)}"
        inst_id = base
        n = 2
        while self.find_instance(inst_id):
            inst_id = f"{base}-{n}"
            n += 1
        return inst_id

    def add_instance(
        self,
        site: str,
        group: str,
        models: list[str] | None = None,
    ) -> dict[str, Any]:
        """在指定站名下新增分组实例。模型名可选，随后可用 /llmm model add 追加。"""
        site = sanitize_id(site)
        group = str(group).strip()
        if not group:
            raise ValueError("分组名不能为空")
        source = self.find_source(site)
        if source is None:
            raise ValueError(
                f"未找到站名 {site} 的一级源，请先执行 /llmm add {site} <base_url> <key>"
            )

        inst_id = self._make_instance_id(site, group)
        instance = {
            "id": inst_id,
            "group": group,
            "enabled": True,
            "models": _normalize_models(models or []),
        }
        source.setdefault("instances", []).append(instance)
        self.save()
        return instance

    def remove_instance(self, instance_id: str) -> bool:
        for src in self.sources():
            for inst in list(src.get("instances", [])):
                if inst.get("id") == instance_id:
                    src["instances"].remove(inst)
                    self._clear_references(instance_id)
                    self.save()
                    return True
        return False

    def remove_source(self, source_id: str) -> bool:
        """删除一级源（包括其下所有实例和模型），并清理引用。"""
        source = self.find_source(source_id)
        if source is None:
            # 也尝试按站名匹配
            for src in self.sources():
                if src.get("site") == source_id:
                    source = src
                    break
        if source is None:
            return False
        # 清理该源下所有实例的引用
        for inst in source.get("instances", []):
            self._clear_references(inst.get("id", ""))
        self.data["sources"].remove(source)
        self.save()
        return True

    def set_instance_enabled(self, instance_id: str, enabled: bool) -> bool:
        inst = self.find_instance(instance_id)
        if inst is None:
            return False
        inst["enabled"] = bool(enabled)
        self.save()
        return True

    def _clear_references(self, instance_id: str) -> None:
        if self.data.get("default_instance") == instance_id:
            self.data["default_instance"] = ""
            self.data["default_model"] = ""
        for umo, val in list(self.data.get("overrides", {}).items()):
            stored_id = val.get("instance_id") if isinstance(val, dict) else val
            if stored_id == instance_id:
                del self.data["overrides"][umo]

    # ---------- 三级：Model ----------

    def add_models(self, instance_id: str, models: list[str]) -> int:
        inst = self.find_instance(instance_id)
        if inst is None:
            raise ValueError(f"未找到实例 {instance_id}，可先 /llmm list 查看现有实例")
        existing = {m["name"] for m in inst.get("models", [])}
        added = 0
        for m in _normalize_models(models):
            if m["name"] not in existing:
                inst.setdefault("models", []).append(m)
                existing.add(m["name"])
                added += 1
        if added:
            self.save()
        return added

    def remove_models(self, instance_id: str, models: list[str]) -> int:
        inst = self.find_instance(instance_id)
        if inst is None:
            return 0
        removed_names = {str(m).strip() for m in models}
        before = len(inst.get("models", []))
        inst["models"] = [
            m for m in inst.get("models", []) if m["name"] not in removed_names
        ]
        removed = before - len(inst["models"])
        if removed:
            # 默认模型被删除时清空模型指针，由 resolve 回退到该实例首个可用模型
            if (
                self.data.get("default_instance") == instance_id
                and self.data.get("default_model") in removed_names
            ):
                self.data["default_model"] = ""
                if not inst.get("models"):
                    self.data["default_instance"] = ""
            self.save()
        return removed

    # ---------- 目录与编号 ----------

    def build_catalog(self) -> list[dict[str, Any]]:
        """按 源 -> 实例 -> 模型 顺序生成全局编号目录。

        序号按 api_base 排序后分配（同 api_base 下保持 source 原有顺序），
        与 /llmm list 显示顺序一致，避免序号跳号。

        每条：{num, model, modalities, instance_id, source_id, site, api_base,
        source_enabled, instance_enabled, disabled}
        """
        catalog: list[dict[str, Any]] = []
        num = 1
        # 按 api_base 排序（Python sorted 是稳定排序，同 api_base 下保持 source 原有顺序）
        sorted_sources = sorted(self.sources(), key=lambda s: str(s.get("api_base", "")))
        for src in sorted_sources:
            for inst in src.get("instances", []):
                models = inst.get("models", []) or []
                for m in models:
                    disabled = not src.get("enabled", True) or not inst.get("enabled", True)
                    catalog.append(
                        {
                            "num": num,
                            "model": m["name"],
                            "modalities": list(m.get("modalities") or DEFAULT_MODALITIES),
                            "instance_id": inst.get("id", ""),
                            "source_id": src.get("id", ""),
                            "site": src.get("site", ""),
                            "api_base": src.get("api_base", ""),
                            "disabled": disabled,
                        }
                    )
                    num += 1
        return catalog

    def search_models(self, query: str) -> list[dict[str, Any]]:
        """模糊搜索模型目录（匹配模型名 / 提供商源唯一ID / 实例ID / 站名 / 接口地址）。

        忽略大小写，并在匹配时容忍连字符 `-` 与下划线 `_` 差异（例如 `gemini3.8`
        可命中 `gemini-3.8-flash`），同时保留 `.` 与 `/` 避免误匹配。空格分隔的
        多个关键词需全部命中（每个关键词命中上述任意字段即可），保留全局序号。
        不搜索密钥或适配器类型。
        """
        keywords = query.casefold().split()
        if not keywords:
            return []

        def _compact(text: str) -> str:
            return text.replace("-", "").replace("_", "")

        kw_pairs = [(kw, _compact(kw)) for kw in keywords]
        matched: list[dict[str, Any]] = []
        for item in self.build_catalog():
            raw_fields = (
                str(item.get("model", "")).casefold(),
                str(item.get("instance_id", "")).casefold(),
                str(item.get("source_id", "")).casefold(),
                str(item.get("site", "")).casefold(),
                str(item.get("api_base", "")).casefold(),
            )
            field_pairs = [(f, _compact(f)) for f in raw_fields]
            if all(
                any(
                    kw in raw or (norm_kw and norm_kw in norm_field)
                    for raw, norm_field in field_pairs
                )
                for kw, norm_kw in kw_pairs
            ):
                matched.append(item)
        return matched

    def find_in_catalog(self, target: str) -> dict[str, Any] | None:
        """按 序号 / 完整路径(实例ID/模型ID) / 模型 ID / 实例 ID 解析目标（优先级从高到低）。"""
        target = str(target).strip()
        if not target:
            return None
        catalog = self.build_catalog()
        # 1. 纯数字 -> 序号
        if target.isdigit():
            num = int(target)
            for item in catalog:
                if item["num"] == num:
                    return item
            return None
        # 2. 完整路径 实例ID/模型ID（如 deepseek_通用/deepseek-chat）
        if "/" in target:
            inst_id, _, model_name = target.partition("/")
            inst_id, model_name = inst_id.strip(), model_name.strip()
            for item in catalog:
                if item["instance_id"] == inst_id and item["model"] == model_name:
                    return item
            return None
        # 3. 模型 ID
        for item in catalog:
            if item["model"] == target:
                return item
        # 4. 实例 ID（取该实例第一个模型）
        for item in catalog:
            if item["instance_id"] == target:
                return item
        return None

    # ---------- 切换与路由 ----------

    def set_default(self, target: str) -> dict[str, Any] | None:
        """设置全局默认（target 同 find_in_catalog 解析规则）。返回命中的目录项。"""
        item = self.find_in_catalog(target)
        if item is None:
            logger.warning("[LLM Manager] set_default 未找到目标 %r", target)
            return None
        self.data["default_instance"] = item["instance_id"]
        self.data["default_model"] = item["model"]
        # 手动改全局主模型后，旧的全局降级不再代表“当前主模型”，立即作废。
        self.data["degraded"] = None
        self.save()
        logger.info(
            "[LLM Manager] set_default 成功 -> instance=%s model=%s",
            item["instance_id"], item["model"],
        )
        return item

    def _related_override_keys(self, umo: str) -> list[str]:
        """找出与 umo 指向同一会话的 override 键。

        指令侧拿到的是完整 umo（如 `Tsumugi:GroupMessage:1121853964`），
        Provider 侧某些调用链只拿到短 session_id（如 `1121853964`）。
        两者互为后缀时视为同一会话，但只在**唯一命中**时采用，避免误伤
        同一数字下属于其他平台/机器人的会话。
        """
        if not umo:
            return []
        overrides = self.data.get("overrides")
        if not isinstance(overrides, dict):
            return []
        keys: list[str] = []
        for key in overrides:
            if not isinstance(key, str) or not key:
                continue
            if key == umo or key.endswith(":" + umo) or umo.endswith(":" + key):
                keys.append(key)
        return keys

    def _lookup_override_key(self, umo: str) -> str | None:
        """返回 umo 对应的实际存储键；精确命中优先，其次唯一后缀命中。"""
        if not umo:
            return None
        overrides = self.data.get("overrides")
        if isinstance(overrides, dict) and umo in overrides:
            return umo
        matches = [key for key in self._related_override_keys(umo) if key != umo]
        return matches[0] if len(matches) == 1 else None

    def set_conversation_override(
        self,
        umo: str,
        target: str,
        origin: str = "user",
    ) -> dict[str, Any] | None:
        """设置会话级切换（同时保存实例与模型，保证精确路由）。

        origin 仅用于兼容旧版本（v3.0.7 及更早会把降级写成本会话粘滞）；
        v3.0.8 起降级改为全局 `degraded` 状态，不再写入 origin。
        """
        item = self.find_in_catalog(target)
        if item is None:
            return None
        record: dict[str, str] = {
            "instance_id": item["instance_id"],
            "model": item["model"],
        }
        if origin and origin != "user":
            record["origin"] = str(origin)
        overrides = self.data.setdefault("overrides", {})
        # 同一会话若残留另一种写法的键（完整 umo / 短 session_id），合并掉，
        # 否则清理一个键后另一个仍会继续生效。只在唯一命中时合并，避免误删
        # 同一数字下其他平台/机器人的会话。
        related = [key for key in self._related_override_keys(umo) if key != umo]
        if len(related) == 1:
            overrides.pop(related[0], None)
        overrides[umo] = record
        self.save()
        return item

    def clear_conversation_override(self, umo: str) -> bool:
        overrides = self.data.setdefault("overrides", {})
        key = self._lookup_override_key(umo)
        if key is not None:
            del overrides[key]
            self.save()
            return True
        return False

    def get_conversation_override(self, umo: str) -> dict[str, str] | None:
        """返回规范化的会话切换；兼容旧版本的纯 instance_id 字符串。"""
        overrides = self.data.setdefault("overrides", {})
        key = self._lookup_override_key(umo)
        raw = overrides.get(key) if key is not None else None
        if not raw:
            return None
        if isinstance(raw, str):
            return {"instance_id": raw, "model": ""}
        if isinstance(raw, dict):
            result = {
                "instance_id": str(raw.get("instance_id") or ""),
                "model": str(raw.get("model") or ""),
            }
            origin = str(raw.get("origin") or "")
            if origin:
                result["origin"] = origin
            return result
        return None

    def resolve(
        self,
        req_model: str | None = None,
        umo: str | None = None,
    ) -> dict[str, Any] | None:
        """路由解析：返回 {source, instance, model_name, model_entry} 或 None。

        优先级：
          1. 请求显式指定的模型（命中目录时）
          2. 会话级 override（umo）
          3. 全局默认（default_instance + default_model）
          4. 第一个启用的实例
        """
        catalog = self.build_catalog()

        def _usable(item: dict[str, Any]) -> bool:
            return not item["disabled"]

        # 1. 请求显式模型
        if req_model:
            matches = [
                item for item in catalog
                if item["model"] == req_model and _usable(item)
            ]
            if len(matches) > 1 and req_model not in self._warned_ambiguous:
                self._warned_ambiguous.add(req_model)
                logger.warning(
                    "[LLM Manager] 模型名 %r 在 %d 个实例中存在，已按目录顺序选择 "
                    "%s；如需精确指定请使用 实例ID/模型ID",
                    req_model,
                    len(matches),
                    f"{matches[0]['instance_id']}/{matches[0]['model']}",
                )
            if matches:
                return self._to_routed(matches[0])

        # 2. 会话级 override（先精确匹配模型，模型被删/停用时回退到实例）
        if umo:
            override = self.get_conversation_override(umo)
            if override:
                override_id = override["instance_id"]
                override_model = override["model"]
                if override_model:
                    for item in catalog:
                        if (
                            item["instance_id"] == override_id
                            and item["model"] == override_model
                            and _usable(item)
                        ):
                            return self._to_routed(item)
                for item in catalog:
                    if item["instance_id"] == override_id and _usable(item):
                        return self._to_routed(item)

        # 3. 全局默认
        default_instance = self.data.get("default_instance", "")
        default_model = self.data.get("default_model", "")
        if default_instance:
            candidates = [i for i in catalog if i["instance_id"] == default_instance]
            if default_model:
                for item in candidates:
                    if item["model"] == default_model and _usable(item):
                        return self._to_routed(item)
            for item in candidates:
                if _usable(item):
                    return self._to_routed(item)

        # 4. 兜底：第一个启用的模型
        for item in catalog:
            if _usable(item):
                return self._to_routed(item)
        return None

    def _to_routed(self, item: dict[str, Any]) -> dict[str, Any]:
        source = self.find_source(item["source_id"])
        inst = self.find_instance(item["instance_id"])
        model_entry = {"name": item["model"], "modalities": item["modalities"]}
        return {
            "source": source,
            "instance": inst,
            "model_name": item["model"],
            "model_entry": model_entry,
        }

    def route_entry(self, instance_id: str, model: str) -> dict[str, Any] | None:
        """按实例 + 模型精确解析可路由项；不存在或已停用时返回 None。"""
        for item in self.build_catalog():
            if (
                item["instance_id"] == instance_id
                and item["model"] == model
                and not item["disabled"]
            ):
                return self._to_routed(item)
        return None

    # ---------- 全局降级（sticky 模式）----------

    def degraded_model(self) -> dict[str, str] | None:
        """返回当前全局降级目标；无降级时返回 None。"""
        raw = self.data.get("degraded")
        if not isinstance(raw, dict):
            return None
        instance_id = str(raw.get("instance_id") or "").strip()
        model = str(raw.get("model") or "").strip()
        if not instance_id or not model:
            return None
        return {"instance_id": instance_id, "model": model}

    def set_degraded(self, instance_id: str, model: str) -> None:
        """记录全局降级目标（主模型冷却期间所有会话共用）。"""
        instance_id = str(instance_id or "").strip()
        model = str(model or "").strip()
        if not instance_id or not model:
            return
        current = self.degraded_model()
        target = {"instance_id": instance_id, "model": model}
        if current == target:
            return
        self.data["degraded"] = target
        self.save()
        logger.info(
            "[LLM Manager] 全局降级到 %s/%s（主模型冷却期间所有会话共用）",
            instance_id,
            model,
        )

    def clear_degraded(self) -> bool:
        """清除全局降级状态，返回是否原本存在。"""
        if self.data.get("degraded") is None:
            return False
        self.data["degraded"] = None
        self.save()
        logger.info("[LLM Manager] 已清除全局降级，回到按主模型路由")
        return True

    # ---------- 故障转移：备选池 ----------

    def fallback_config(self) -> dict[str, Any]:
        """返回规范化后的 fallback 配置；缺失时补默认值。"""
        fb = self.data.get("fallback")
        if not isinstance(fb, dict):
            fb = _normalize_fallback(fb)
            self.data["fallback"] = fb
        return fb

    def set_fallback_enabled(self, enabled: bool) -> bool:
        """启用/停用故障转移。空池时拒绝启用。"""
        fb = self.fallback_config()
        if enabled and not fb["pool"]:
            return False
        changed = fb["enabled"] != bool(enabled)
        fb["enabled"] = bool(enabled)
        if not enabled:
            self.data["degraded"] = None
        if changed:
            self.save()
        return True

    def set_fallback_mode(self, mode: str) -> bool:
        mode = str(mode or "").strip().lower()
        if mode not in FALLBACK_MODES:
            return False
        changed = self.fallback_config()["mode"] != mode
        self.fallback_config()["mode"] = mode
        if mode != "sticky":
            self.data["degraded"] = None
        if changed:
            self.save()
        return True

    def set_fallback_max(self, attempts: int) -> bool:
        try:
            value = int(attempts)
        except (TypeError, ValueError):
            return False
        if not MIN_FALLBACK_ATTEMPTS <= value <= MAX_FALLBACK_ATTEMPTS:
            return False
        self.fallback_config()["max_attempts"] = value
        self.save()
        return True

    def set_fallback_cooldown(self, seconds: int) -> bool:
        try:
            value = int(seconds)
        except (TypeError, ValueError):
            return False
        if not 0 <= value <= MAX_FALLBACK_COOLDOWN:
            return False
        self.fallback_config()["cooldown_seconds"] = value
        self.save()
        return True

    def add_fallback_targets(self, targets: list[str]) -> dict[str, Any]:
        """按目标解析并追加到备选池，返回详细结果（不抛异常）。"""
        fb = self.fallback_config()
        pool: list[dict[str, str]] = fb["pool"]
        existing = {(e["instance_id"], e["model"]) for e in pool}
        start_index = len(pool) + 1
        added: list[dict[str, Any]] = []
        duplicates: list[str] = []
        not_found: list[str] = []
        overflow: list[str] = []

        for target in targets:
            target = str(target).strip()
            if not target:
                continue
            item = self.find_in_catalog(target)
            if item is None:
                not_found.append(target)
                continue
            key = (item["instance_id"], item["model"])
            if key in existing:
                duplicates.append(target)
                continue
            if len(pool) >= MAX_FALLBACK_POOL:
                overflow.append(target)
                continue
            entry = {"instance_id": item["instance_id"], "model": item["model"]}
            pool.append(entry)
            existing.add(key)
            added.append({
                "num": item["num"],
                "instance_id": item["instance_id"],
                "model": item["model"],
                "disabled": bool(item["disabled"]),
            })

        if added:
            self.save()
        return {
            "added": added,
            "duplicates": duplicates,
            "not_found": not_found,
            "overflow": overflow,
            "start_index": start_index,
            "pool_size": len(pool),
            "enabled": bool(fb["enabled"]),
        }

    def remove_fallback_indexes(self, indexes: list[int]) -> dict[str, Any]:
        """按 1-based 池序号删除；池清空后自动关闭故障转移。"""
        fb = self.fallback_config()
        pool: list[dict[str, str]] = fb["pool"]
        valid: list[int] = []
        invalid: list[int] = []
        for index in indexes:
            if 1 <= index <= len(pool):
                if index not in valid:
                    valid.append(index)
            else:
                invalid.append(index)

        removed: list[dict[str, Any]] = []
        for index in sorted(valid, reverse=True):
            entry = pool.pop(index - 1)
            removed.append({
                "index": index,
                "instance_id": entry["instance_id"],
                "model": entry["model"],
            })
        removed.sort(key=lambda x: x["index"])

        if removed:
            auto_disabled = False
            if not pool and fb["enabled"]:
                fb["enabled"] = False
                auto_disabled = True
            self.data["degraded"] = None
            self.save()
        else:
            auto_disabled = False

        return {
            "removed": removed,
            "invalid": invalid,
            "pool_size": len(pool),
            "enabled": bool(fb["enabled"]),
            "auto_disabled": auto_disabled,
        }

    def move_fallback(self, index: int, new_index: int) -> bool:
        """把 1-based 池序号移动到新位置。

        调整顺序会同时清除该池的运行时冷却与全局降级，并清掉旧版本遗留的
        会话粘滞：否则旧顺序留下的状态会让新顺序“看起来没生效”。
        """
        pool: list[dict[str, str]] = self.fallback_config()["pool"]
        if not (1 <= index <= len(pool) and 1 <= new_index <= len(pool)):
            return False
        if index == new_index:
            return True
        entry = pool.pop(index - 1)
        pool.insert(new_index - 1, entry)
        cooled = self._clear_pool_cooldowns()
        released = self.clear_fallback_overrides()
        had_degraded = self.data.get("degraded") is not None
        self.data["degraded"] = None
        self.save()
        if cooled or released or had_degraded:
            logger.info(
                "[LLM Manager] 备选池顺序已调整，清除 %s 个冷却、%s 个旧会话粘滞、"
                "全局降级=%s，下一次请求按新顺序重试",
                cooled,
                released,
                "是" if had_degraded else "否",
            )
        return True

    def clear_fallback(self) -> int:
        """清空备选池并自动关闭故障转移，返回清除条数。"""
        fb = self.fallback_config()
        count = len(fb["pool"])
        was_enabled = bool(fb["enabled"])
        cooled = self._clear_pool_cooldowns()
        fb["pool"] = []
        fb["enabled"] = False
        released = self.clear_fallback_overrides()
        had_degraded = self.data.get("degraded") is not None
        self.data["degraded"] = None
        if count or was_enabled or cooled or released or had_degraded:
            self.save()
        return count

    def clear_fallback_overrides(self) -> int:
        """撤销旧版本写入的会话粘滞（origin=fallback），返回撤销条数。

        v3.0.8 起降级不再写会话粘滞，仅用于清理升级前遗留的数据；
        用户手动 /llmm use -c 的切换没有 origin 标记，不受影响。
        """
        overrides = self.data.get("overrides")
        if not isinstance(overrides, dict) or not overrides:
            return 0
        targets = [
            umo
            for umo, record in overrides.items()
            if isinstance(record, dict) and record.get("origin") == "fallback"
        ]
        for umo in targets:
            overrides.pop(umo, None)
        return len(targets)

    def _clear_pool_cooldowns(self) -> int:
        """清除备选池条目当前的运行时冷却，返回清理条数。"""
        catalog = {
            (item["instance_id"], item["model"]): item
            for item in self.build_catalog()
        }
        cleared = 0
        with self._cooldown_lock:
            for entry in self.fallback_config()["pool"]:
                key = (entry["instance_id"], entry["model"])
                item = catalog.get(key)
                source_id = item["source_id"] if item else ""
                removed = self._model_cooldowns.pop(key, None) is not None
                self._model_fail_streaks.pop(key, None)
                if source_id and self._source_cooldowns.pop(source_id, None) is not None:
                    removed = True
                if source_id:
                    self._source_fail_streaks.pop(source_id, None)
                if removed:
                    cleared += 1
        return cleared

    def resolve_fallback_entries(
        self,
        required_modalities: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """把池内条目解析成可用路由；跳过缺失、停用、重复和能力不满足的条目。"""
        catalog = self.build_catalog()
        index = {
            (item["instance_id"], item["model"]): item for item in catalog
        }
        required = set(required_modalities or ())
        result: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for entry in self.fallback_config()["pool"]:
            key = (entry["instance_id"], entry["model"])
            if key in seen:
                continue
            item = index.get(key)
            if item is None or item["disabled"]:
                continue
            if required and not required.issubset(set(item["modalities"])):
                continue
            seen.add(key)
            result.append(self._to_routed(item))
        return result

    def fallback_status(self) -> list[dict[str, Any]]:
        """返回备选池的展示状态（含冷却剩余秒数），不发起任何调用。"""
        catalog = self.build_catalog()
        index = {
            (item["instance_id"], item["model"]): item for item in catalog
        }
        result: list[dict[str, Any]] = []
        for position, entry in enumerate(self.fallback_config()["pool"], 1):
            key = (entry["instance_id"], entry["model"])
            item = index.get(key)
            if item is None:
                status = "missing"
            elif item["disabled"]:
                status = "disabled"
            else:
                status = "ok"
            source_id = item["source_id"] if item else ""
            remaining = self.cooldown_remaining(
                entry["instance_id"], entry["model"], source_id
            )
            result.append({
                "index": position,
                "instance_id": entry["instance_id"],
                "model": entry["model"],
                "status": status,
                "num": item["num"] if item else None,
                "modalities": list(item["modalities"]) if item else [],
                "source_id": source_id,
                "cooldown": remaining,
            })
        return result

    # ---------- 运行时冷却（不持久化）----------

    def mark_cooldown(
        self,
        instance_id: str,
        model: str,
        source_id: str,
        seconds: int,
        scope: str = "model",
    ) -> None:
        """标记模型或整个 source 冷却。seconds <= 0 表示不冷却。"""
        if seconds <= 0:
            return
        until = time.monotonic() + int(seconds)
        with self._cooldown_lock:
            now = time.monotonic()
            self._model_cooldowns = {
                key: value for key, value in self._model_cooldowns.items()
                if value > now
            }
            self._source_cooldowns = {
                key: value for key, value in self._source_cooldowns.items()
                if value > now
            }
            if scope == "source" and source_id:
                self._source_cooldowns[source_id] = until
            else:
                self._model_cooldowns[(instance_id, model)] = until

    def mark_failure_cooldown(
        self,
        instance_id: str,
        model: str,
        source_id: str,
        base_seconds: int,
        scope: str = "model",
        hint_seconds: int | None = None,
    ) -> tuple[int, int]:
        """按连续失败次数做指数退避冷却，并尊重上游明确给出的解封时间。

        base_seconds <= 0 表示关闭冷却，直接返回 (0, 0)。
        返回 (实际冷却秒数, 当前连续失败次数)。
        """
        base = int(base_seconds or 0)
        if base <= 0:
            return 0, 0
        with self._cooldown_lock:
            now = time.monotonic()
            self._model_cooldowns = {
                key: value for key, value in self._model_cooldowns.items()
                if value > now
            }
            self._source_cooldowns = {
                key: value for key, value in self._source_cooldowns.items()
                if value > now
            }
            use_source = scope == "source" and bool(source_id)
            if use_source:
                streak = self._source_fail_streaks.get(source_id, 0) + 1
                self._source_fail_streaks[source_id] = streak
            else:
                key = (instance_id, model)
                streak = self._model_fail_streaks.get(key, 0) + 1
                self._model_fail_streaks[key] = streak

            backoff_cap = max(base, MAX_BACKOFF_COOLDOWN_SECONDS)
            effective = min(base * (2 ** min(streak - 1, 6)), backoff_cap)
            if hint_seconds is not None and int(hint_seconds) > 0:
                hint_capped = min(int(hint_seconds), MAX_UPSTREAM_COOLDOWN_SECONDS)
                effective = max(effective, hint_capped)

            until = now + effective
            if use_source:
                self._source_cooldowns[source_id] = until
            else:
                self._model_cooldowns[(instance_id, model)] = until
            return int(effective), streak

    def fail_streak(
        self,
        instance_id: str,
        model: str,
        source_id: str = "",
    ) -> int:
        """返回该模型/源当前的连续失败次数（0 表示健康或已重置）。"""
        with self._cooldown_lock:
            streak = self._model_fail_streaks.get((instance_id, model), 0)
            if source_id:
                streak = max(streak, self._source_fail_streaks.get(source_id, 0))
            return streak

    def clear_cooldown(self, instance_id: str, model: str, source_id: str) -> None:
        """调用成功后清除该模型与 source 的冷却及退避计数。"""
        with self._cooldown_lock:
            self._model_cooldowns.pop((instance_id, model), None)
            self._model_fail_streaks.pop((instance_id, model), None)
            if source_id:
                self._source_cooldowns.pop(source_id, None)
                self._source_fail_streaks.pop(source_id, None)

    def cooldown_remaining(
        self,
        instance_id: str,
        model: str,
        source_id: str = "",
    ) -> int:
        """返回剩余冷却秒数（向上取整），0 表示未冷却。"""
        with self._cooldown_lock:
            now = time.monotonic()
            until = self._model_cooldowns.get((instance_id, model), 0.0)
            if source_id:
                until = max(until, self._source_cooldowns.get(source_id, 0.0))
        remaining = until - now
        if remaining <= 0:
            return 0
        return int(remaining) + (1 if remaining % 1 else 0)

    def is_cooling(self, instance_id: str, model: str, source_id: str = "") -> bool:
        return self.cooldown_remaining(instance_id, model, source_id) > 0

    def try_begin_probe(self, instance_id: str, model: str) -> bool:
        """单并发探活锁：成功占位返回 True，已在探活中返回 False。"""
        key = (instance_id, model)
        with self._cooldown_lock:
            if key in self._probing_keys:
                return False
            self._probing_keys.add(key)
            return True

    def end_probe(self, instance_id: str, model: str) -> None:
        with self._cooldown_lock:
            self._probing_keys.discard((instance_id, model))

    def is_probing(self, instance_id: str, model: str) -> bool:
        with self._cooldown_lock:
            return (instance_id, model) in self._probing_keys

    def reset_cooldowns(self) -> None:
        """清空全部运行时冷却、退避计数与探活状态（测试与手动恢复用）。"""
        with self._cooldown_lock:
            self._model_cooldowns.clear()
            self._source_cooldowns.clear()
            self._model_fail_streaks.clear()
            self._source_fail_streaks.clear()
            self._probing_keys.clear()

    # ---------- 从 AstrBot 系统配置导入 ----------

    def import_from_astrbot_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """从 AstrBot cmd_config.json 导入 provider_sources 和 provider。

        映射关系：
          provider_sources → Source（site=provider 字段, api_base, key, type...）
          provider 按 provider_source_id 分组 → Instance（id=源ID, group="默认"）
          provider.model → Model（带 modalities）

        跳过没有 provider_source_id 的条目（如 dashscope agent_runner）。
        幂等：已存在的 source/instance/model 不重复创建。
        """
        sources_cfg = config.get("provider_sources", []) or []
        providers_cfg = config.get("provider", []) or []

        providers_by_source: dict[str, list[dict[str, Any]]] = {}
        skipped: list[str] = []
        for p in providers_cfg:
            psid = p.get("provider_source_id")
            if not psid:
                skipped.append(str(p.get("id", "?")))
                continue
            providers_by_source.setdefault(psid, []).append(p)

        imported_sources = 0
        imported_instances = 0
        imported_models = 0

        for src_cfg in sources_cfg:
            src_id = str(src_cfg.get("id", "")).strip()
            api_base = str(src_cfg.get("api_base") or "").rstrip("/")
            if not src_id or not api_base:
                continue

            # 查找或创建 Source（按 provider_source 的 id 匹配，每个 provider_source 都是独立的 source，
            # 保留自己的 key——即使 api_base 相同，不同 key 对应中转后台不同的分组权限）
            source = self.find_source(src_id)

            if source is None:
                source = {
                    "id": src_id,
                    "site": str(src_cfg.get("provider", src_id)),
                    "type": str(src_cfg.get("type", "openai_chat_completion")),
                    "provider_type": str(src_cfg.get("provider_type", "chat_completion")),
                    "api_base": api_base,
                    "key": list(src_cfg.get("key", []) or []),
                    "timeout": int(src_cfg.get("timeout", 120)),
                    "proxy": str(src_cfg.get("proxy", "")),
                    "custom_headers": dict(src_cfg.get("custom_headers", {}) or {}),
                    "enabled": bool(src_cfg.get("enable", True)),
                    "instances": [],
                }
                self.data["sources"].append(source)
                imported_sources += 1
            else:
                # 已存在的 source，同步更新 key/api_base/type/启停（防止用户在 WebUI 改了配置）
                source["key"] = list(src_cfg.get("key", []) or [])
                source["api_base"] = api_base
                source["type"] = str(src_cfg.get("type", "openai_chat_completion"))
                source["provider_type"] = str(src_cfg.get("provider_type", "chat_completion"))
                source["timeout"] = int(src_cfg.get("timeout", 120))
                source["proxy"] = str(src_cfg.get("proxy", ""))
                source["custom_headers"] = dict(src_cfg.get("custom_headers", {}) or {})
                source["enabled"] = bool(src_cfg.get("enable", True))

            # 查找或创建 Instance（id=源ID，即提供商源唯一 ID）
            instance = None
            for inst in source.get("instances", []):
                if inst.get("id") == src_id:
                    instance = inst
                    break

            if instance is None:
                instance = {
                    "id": src_id,
                    "group": "默认",
                    "enabled": True,
                    "models": [],
                }
                source.setdefault("instances", []).append(instance)
                imported_instances += 1

            # 收集该源下所有 provider 的模型
            existing_models = {m["name"] for m in instance.get("models", [])}
            for p in providers_by_source.get(src_id, []):
                model_name = str(p.get("model", "")).strip()
                if not model_name or model_name in existing_models:
                    continue
                modalities = p.get("modalities") or DEFAULT_MODALITIES
                instance.setdefault("models", []).append({
                    "name": model_name,
                    "modalities": list(modalities),
                })
                existing_models.add(model_name)
                imported_models += 1

            # 实例启停：关联的 provider 至少一个启用则实例启用
            linked = providers_by_source.get(src_id, [])
            if linked:
                instance["enabled"] = any(p.get("enable", True) for p in linked)

        # ---------- 自动保留原默认模型 ----------
        # 读取 cmd_config.json 里原来的默认提供商，解析出源ID/模型名，
        # 在插件目录中匹配并设为全局默认，避免安装插件后默认模型被兜底逻辑改掉。
        # AstrBot 4.29 起 provider_settings.default_provider_id 被移除，
        # 默认提供商迁到 agent_runner.config.model.provider_id。
        original_default = ""
        auto_default_set = False
        try:
            provider_settings = config.get("provider_settings", {}) or {}
            original_default = str(
                provider_settings.get("default_provider_id", "") or ""
            )
            if not original_default:
                agent_runner = config.get("agent_runner", {}) or {}
                ar_config = (
                    agent_runner.get("config", {}) or {}
                    if isinstance(agent_runner, dict) else {}
                )
                ar_model = ar_config.get("model", {}) if isinstance(ar_config, dict) else {}
                if isinstance(ar_model, dict):
                    original_default = str(ar_model.get("provider_id", "") or "")
            # 兜底：仍为空时尝试从 provider_pool 取第一个
            if not original_default:
                pool = provider_settings.get("provider_pool", []) or []
                if pool:
                    first = pool[0]
                    if isinstance(first, str):
                        original_default = first
                    elif isinstance(first, dict):
                        original_default = str(
                            first.get("id", "") or first.get("provider_id", "")
                        )
        except Exception:  # noqa: BLE001
            original_default = ""

        if original_default and not self.data.get("default_instance", ""):
            # 只有实例 ID 时使用该实例的第一个可用模型
            if "/" not in original_default:
                for item in self.build_catalog():
                    if item["instance_id"] == original_default and not item["disabled"]:
                        self.data["default_instance"] = item["instance_id"]
                        self.data["default_model"] = item["model"]
                        auto_default_set = True
                        break

        if (
            original_default
            and "/" in original_default
            and not self.data.get("default_instance", "")  # 不覆盖用户已设的默认
        ):
            orig_src_id, _, orig_model = original_default.partition("/")
            orig_src_id, orig_model = orig_src_id.strip(), orig_model.strip()
            # 排除指向 llm_manager 自己的情况（用户已把默认改成插件自身）
            is_self = any(
                str(s.get("id", "")) == orig_src_id
                and str(s.get("type", "")) == "llm_manager"
                for s in sources_cfg
            )
            if not is_self:
                for item in self.build_catalog():
                    if (
                        item["instance_id"] == orig_src_id
                        and item["model"] == orig_model
                        and not item["disabled"]
                    ):
                        self.data["default_instance"] = item["instance_id"]
                        self.data["default_model"] = item["model"]
                        auto_default_set = True
                        break

        self.save()
        return {
            "imported_sources": imported_sources,
            "imported_instances": imported_instances,
            "imported_models": imported_models,
            "skipped": skipped,
            "total_sources": len(self.data["sources"]),
            "total_models": len(self.build_catalog()),
            "original_default": original_default,
            "auto_default_set": auto_default_set,
        }

    # ---------- 手动同步（解决手动修改 cmd_config.json 后不同步的问题）----------

    def resync_from_astrbot_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """从 AstrBot 配置完全重建 sources（先清空再导入）。

        用于用户手动在 WebUI 删除/修改供应商后，让插件配置与系统配置同步。
        保留 default_instance/default_model（如果目标仍存在），清理无效 overrides。
        """
        # 1. 保存当前设置
        old_default_instance = self.data.get("default_instance", "")
        old_default_model = self.data.get("default_model", "")
        old_overrides = dict(self.data.get("overrides", {}))
        old_source_count = len(self.sources())
        old_model_count = len(self.build_catalog())

        # 重建前先备份，避免手动添加的源/模型被误删后无法恢复
        backup_path = self.path.with_name(self.path.name + ".bak")
        try:
            if self.path.exists():
                backup_path.write_bytes(self.path.read_bytes())
        except OSError as e:  # noqa: BLE001
            logger.warning("[LLM Manager] resync 备份失败：%s", e)

        # 2. 清空 sources（保留 default/overrides 字段，后面恢复）
        # 重建后旧的冷却与全局降级都不再代表现有配置，一并作废。
        self.data["sources"] = []
        self.data["degraded"] = None
        self.reset_cooldowns()

        # 3. 重新导入（import 是幂等的，此时 sources 为空，会全部新建）
        result = self.import_from_astrbot_config(config)

        # 4. 恢复 default（优先精确匹配 实例+模型，其次匹配实例，找不到则清空）
        default_preserved = False
        if old_default_instance:
            catalog = self.build_catalog()
            # 精确匹配
            for item in catalog:
                if item["instance_id"] == old_default_instance and item["model"] == old_default_model:
                    self.data["default_instance"] = old_default_instance
                    self.data["default_model"] = old_default_model
                    default_preserved = True
                    break
            # 只匹配实例（用该实例第一个模型）
            if not default_preserved:
                for item in catalog:
                    if item["instance_id"] == old_default_instance:
                        self.data["default_instance"] = old_default_instance
                        self.data["default_model"] = item["model"]
                        default_preserved = True
                        break
            if not default_preserved:
                self.data["default_instance"] = ""
                self.data["default_model"] = ""

        # 5. 清理无效 overrides（实例已被删除的；模型被删则回退到实例首个模型）
        valid_instances = {inst["id"] for inst in self.instances()}
        valid_models = {
            (item["instance_id"], item["model"]) for item in self.build_catalog()
        }
        cleaned_overrides: dict[str, dict[str, str]] = {}
        for umo, val in old_overrides.items():
            if isinstance(val, dict):
                iid = str(val.get("instance_id") or "")
                model = str(val.get("model") or "")
            else:
                iid, model = str(val or ""), ""
            if iid not in valid_instances:
                continue
            if model and (iid, model) not in valid_models:
                model = ""
            cleaned_overrides[umo] = {"instance_id": iid, "model": model}
        self.data["overrides"] = cleaned_overrides
        overrides_cleaned = len(old_overrides) - len(cleaned_overrides)

        # 6. 保存
        self.save()

        return {
            "old_sources": old_source_count,
            "old_models": old_model_count,
            "new_sources": result["total_sources"],
            "new_models": result["total_models"],
            "default_preserved": default_preserved,
            "overrides_cleaned": overrides_cleaned,
            "skipped": result["skipped"],
            "backup_file": backup_path.name if backup_path.exists() else "",
        }
