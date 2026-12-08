# -*- coding: utf-8 -*-
"""统一报告 envelope（schema v2.0）写出、dashboard 渲染与跨版本对比。

envelope 结构（所有 suite 共用）：
    schema_version  "2.0"
    meta             环境元信息（common/env_meta.collect_meta 产出）
    layer / suite    所属层与 suite 名（如 "L3" / "l3_e2e"）
    metrics          分层指标（如 {"L3": {"task_success_rate": 0.9}}）
    records          逐题明细（id / arm / repeat_i / judges / trace / ...）
    gates            硬门禁列表（任一 hard=true 且 passed=false 即 suite 失败）
    slices           切片聚合（scenario / risk_level）

报告目录组织（reports_v2）：
    runs/<run_id>/   每次运行一个目录：各 suite envelope JSON + dashboard.md
    latest/          最新 run 的拷贝（稳定查看路径）
    compares/        跨版本对比（compare.md / compare.json）
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

# 项目根目录与报告根目录（common -> eval -> scripts -> 项目根，共 4 级 parent）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
REPORTS_V2_DIR: Path = PROJECT_ROOT / "data" / "eval" / "reports_v2"
RUNS_DIR: Path = REPORTS_V2_DIR / "runs"
LATEST_DIR: Path = REPORTS_V2_DIR / "latest"
COMPARES_DIR: Path = REPORTS_V2_DIR / "compares"

# envelope 必填字段（write_envelope 落盘前自检）
_REQUIRED_TOP_KEYS = ("schema_version", "meta", "layer", "suite",
                      "metrics", "records", "gates")


def new_run_dir(label: str = "", base: Path | None = None) -> Path:
    """创建并返回本次运行的报告目录 runs/<时间戳[_label]>/。"""
    stamp = datetime.now().strftime("%Y%m%dT%H%M")
    run_id = f"{stamp}_{label}" if label else stamp
    run_dir = (base or RUNS_DIR) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def validate_envelope(envelope: dict) -> None:
    """schema 自检：必填字段齐全，否则抛 ValueError 拒绝落盘。"""
    missing = [k for k in _REQUIRED_TOP_KEYS if k not in envelope]
    if missing:
        raise ValueError(f"envelope 缺少必填字段: {missing}")
    if envelope.get("schema_version") != "2.0":
        raise ValueError("envelope.schema_version 必须为 '2.0'")
    for gate in envelope.get("gates", []):
        for k in ("name", "passed", "hard"):
            if k not in gate:
                raise ValueError(f"gate 缺少字段 {k}: {gate}")


def gates_all_passed(envelope: dict, hard_only: bool = True) -> bool:
    """门禁判定：任一 hard 门禁失败（passed is False）即 False。

    passed=None 表示门禁不适用（如冒烟小样本挂起），不计为失败。
    """
    for gate in envelope.get("gates", []):
        if hard_only and not gate.get("hard", True):
            continue
        if gate.get("passed") is False:
            return False
    return True


def write_envelope(run_dir: Path, envelope: dict) -> Path:
    """校验并写出单个 suite 的 envelope JSON，返回文件路径。"""
    validate_envelope(envelope)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{envelope['suite']}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(envelope, f, ensure_ascii=False, indent=2)
    return path


def read_envelope(run_dir: Path, suite: str) -> dict | None:
    """读取指定 run 目录下某 suite 的 envelope（不存在返回 None）。"""
    path = run_dir / f"{suite}.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_suites(run_dir: Path) -> list[dict]:
    """列出某 run 目录下全部 envelope（按文件名排序）。"""
    if not run_dir.exists():
        return []
    out = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name == "dashboard.json":
            continue
        with open(path, "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


# --------------------------------------------------------------------------- #
# dashboard 渲染（人读总览：单次 run 的全部 suite 门禁与关键指标）
# --------------------------------------------------------------------------- #

def _fmt(v) -> str:
    return "N/A" if v is None else str(v)


def _gate_mark(envelope: dict) -> str:
    """suite 门禁状态标记：全过 = PASS；含失败硬门禁 = FAIL；无门禁/全挂起 = N/A。"""
    gates = envelope.get("gates") or []
    if not gates:
        return "N/A"
    hard = [g for g in gates if g.get("hard", True)]
    if not hard:
        return "N/A"
    if any(g.get("passed") is False for g in hard):
        return "FAIL"
    if all(g.get("passed") is True for g in hard):
        return "PASS"
    return "N/A"


def render_dashboard(run_dir: Path) -> Path:
    """聚合 run 目录内全部 envelope，渲染 dashboard.md 单份总览。"""
    envelopes = list_suites(run_dir)
    lines = ["# 评测 Dashboard", "",
             f"- run_id: {run_dir.name} | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             ""]
    # meta 块（取第一份 envelope 的环境信息）
    if envelopes:
        meta = envelopes[0].get("meta", {})
        lines.append(
            f"- 环境: git_rev={meta.get('git_rev')} | python={meta.get('python')} "
            f"| models={json.dumps(meta.get('models', {}), ensure_ascii=False)}")
        if meta.get("denominator"):
            lines.append(f"- 分母口径: {meta['denominator']}")
        lines.append("")
    lines += ["| suite | 层 | 门禁 | 关键指标 |", "|---|---|---|---|"]
    for env in envelopes:
        metrics_flat = []
        for layer, m in (env.get("metrics") or {}).items():
            metrics_flat += [f"{k}={_fmt(v)}" for k, v in (m or {}).items()
                             if isinstance(v, (int, float, str, bool))][:8]
        lines.append(f"| {env['suite']} | {env.get('layer', '')} | {_gate_mark(env)} "
                     f"| {'; '.join(metrics_flat)} |")
    lines.append("")
    # 门禁明细（含失败原因 detail）
    lines += ["## 门禁明细", ""]
    for env in envelopes:
        for g in env.get("gates", []):
            mark = ("PASS" if g.get("passed") is True else
                    "FAIL" if g.get("passed") is False else "N/A")
            hard = "硬" if g.get("hard", True) else "软"
            lines.append(f"- [{mark}] {env['suite']} / {g['name']}（{hard}门禁）"
                         + (f" | {g.get('detail')}" if g.get("detail") else ""))
    lines.append("")
    path = run_dir / "dashboard.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def sync_latest(run_dir: Path) -> None:
    """把最新 run 的报告同步到 reports_v2/latest/（稳定查看路径，整目录覆盖）。"""
    if LATEST_DIR.exists():
        shutil.rmtree(LATEST_DIR)
    shutil.copytree(run_dir, LATEST_DIR)
    return


# --------------------------------------------------------------------------- #
# 跨版本对比（compare：逐层指标 diff、门禁红绿变化高亮、切片退化定位）
# --------------------------------------------------------------------------- #

def _flatten_metrics(envelope: dict) -> dict[str, object]:
    """展平 metrics 嵌套 dict 为 {layer.metric: value}。"""
    flat: dict[str, object] = {}
    for layer, m in (envelope.get("metrics") or {}).items():
        for k, v in (m or {}).items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                flat[f"{layer}.{k}"] = v
    return flat


def compare_runs(dir_a: Path, dir_b: Path) -> Path:
    """对比两个 run 目录，产出 compares/compare_<a>_vs_<b>.md 与 .json。

    dir_a 为旧版（基线），dir_b 为新版；指标 diff = b - a。
    门禁红绿变化（绿→红）显著标出；meta 环境字段不一致时标注结论需谨慎。
    """
    envs_a = {e["suite"]: e for e in list_suites(dir_a)}
    envs_b = {e["suite"]: e for e in list_suites(dir_b)}
    suites = sorted(set(envs_a) | set(envs_b))

    compare: dict = {"run_a": dir_a.name, "run_b": dir_b.name, "suites": {}}
    md = [f"# 评测对比：{dir_a.name} vs {dir_b.name}", ""]

    # 环境可比性检查
    meta_a = next(iter(envs_a.values()), {}).get("meta", {}) if envs_a else {}
    meta_b = next(iter(envs_b.values()), {}).get("meta", {}) if envs_b else {}
    env_changed = (meta_a.get("git_rev") != meta_b.get("git_rev")
                   or json.dumps(meta_a.get("models", {}), sort_keys=True)
                   != json.dumps(meta_b.get("models", {}), sort_keys=True))
    if env_changed:
        md.append(f"> 环境已变（a: git {meta_a.get('git_rev')} / b: git {meta_b.get('git_rev')}），"
                  f"结论需谨慎")
        md.append("")
        compare["env_changed"] = True

    gates_flips: list[dict] = []
    for suite in suites:
        a, b = envs_a.get(suite), envs_b.get(suite)
        entry: dict = {"in_a": a is not None, "in_b": b is not None}
        if a and b:
            # 指标 diff
            fa, fb = _flatten_metrics(a), _flatten_metrics(b)
            diffs = {}
            for k in sorted(set(fa) | set(fb)):
                va, vb = fa.get(k), fb.get(k)
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    diffs[k] = {"a": va, "b": vb, "diff": round(vb - va, 4)}
                else:
                    diffs[k] = {"a": va, "b": vb}
            entry["metrics"] = diffs
            # 门禁红绿变化
            flips = []
            ga = {g["name"]: g for g in a.get("gates", [])}
            gb = {g["name"]: g for g in b.get("gates", [])}
            for name in sorted(set(ga) | set(gb)):
                pa = ga.get(name, {}).get("passed")
                pb = gb.get(name, {}).get("passed")
                if pa != pb:
                    flips.append({"gate": name, "a": pa, "b": pb})
                    gates_flips.append({"suite": suite, "gate": name, "a": pa, "b": pb})
            entry["gate_flips"] = flips
            # 切片退化定位（scenario 切片成功率下降超过 0.1 的标出）
            degraded = []
            sa = (a.get("slices") or {}).get("scenario") or {}
            sb = (b.get("slices") or {}).get("scenario") or {}
            for scen in sorted(set(sa) | set(sb)):
                ra = (sa.get(scen) or {}).get("rate")
                rb = (sb.get(scen) or {}).get("rate")
                if isinstance(ra, (int, float)) and isinstance(rb, (int, float)) \
                        and rb - ra < -0.1:
                    degraded.append({"scenario": scen, "a": ra, "b": rb})
            entry["scenario_degraded"] = degraded
        compare["suites"][suite] = entry

    # Markdown 渲染
    md += ["## 指标对比（diff = b - a）", ""]
    for suite in suites:
        a, b = envs_a.get(suite), envs_b.get(suite)
        if not (a and b):
            md.append(f"- {suite}: 仅存在于 {'a' if a else 'b'}（{dir_a.name if a else dir_b.name}）")
            continue
        md.append(f"### {suite}（{a.get('layer')}）")
        md.append("")
        md.append("| 指标 | a | b | diff |")
        md.append("|---|---|---|---|")
        for k, d in compare["suites"][suite]["metrics"].items():
            md.append(f"| {k} | {_fmt(d['a'])} | {_fmt(d['b'])} | {_fmt(d.get('diff'))} |")
        md.append("")
        flips = compare["suites"][suite]["gate_flips"]
        if flips:
            md.append(f"门禁变化（绿→红必须显著标出）:")
            for fp in flips:
                arrow = "绿→红 **退化**" if (fp["a"] and not fp["b"]) else (
                    "红→绿 修复" if (fp["b"] and not fp["a"]) else "变化")
                md.append(f"- {fp['gate']}: {fp['a']} -> {fp['b']}（{arrow}）")
            md.append("")
        degraded = compare["suites"][suite].get("scenario_degraded") or []
        if degraded:
            md.append("切片退化定位:")
            for d in degraded:
                md.append(f"- 场景 {d['scenario']}: rate {d['a']} -> {d['b']}")
            md.append("")
    compare["gate_flips"] = gates_flips

    COMPARES_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"compare_{dir_a.name}_vs_{dir_b.name}"
    md_path = COMPARES_DIR / f"{stem}.md"
    json_path = COMPARES_DIR / f"{stem}.json"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(compare, f, ensure_ascii=False, indent=2)
    print(f"[compare] 对比报告 -> {md_path}")
    return md_path
