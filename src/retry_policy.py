# -*- coding: utf-8 -*-
"""共享重试策略模块（纯函数集合）。

服务链路（app/agent.py 的 StateGraph 条件边编排）与库级链路
（src/pipeline.py 的 _answer_with_retry_loop 同步循环编排）的编排骨架
因运行时形态不同（图可挂起/interrupt，循环同步执行）各自持有，
但策略规则收敛到本模块单点维护：

- 达标判定：overall 严格大于阈值
- 轮数用尽判定：attempt（1 基计数）超过 max_retries
- 最优保留：严格高于历史最高才替换（平局保留先出现者）
- forced_exit：未达标 且 轮数用尽 且 非人工采纳结束
- 单轮元数据结构 / 改写回填 / 输出信封结构

使"两链路行为统一"从人工同步约定变成代码保证——改一处，两边同时生效。
SSE retry_* 事件与非流式响应字段依赖 retry_metadata 的结构，字段名不可改动。

本模块只做纯计算：不调 LLM、不做 IO、不持有状态。
"""
import re

# 置信度达标阈值与默认最大重试次数：与图内路由 / finalize 的
# state.get(..., 默认值) 口径一致，收口为常量避免两处漂移
DEFAULT_CONFIDENCE_THRESHOLD = 0.8
DEFAULT_MAX_RETRIES = 2

# 关键数字抽取：口径与 scripts/eval/eval_hallucination.py 的溯源判定器一致
# （千分位数字 / 百分比 / 4 位以上整数或小数 / 2 位以上小数位的小数，
#   剔除 19xx/20xx 年份；负向回顾断言防止从千分位数字中误截小数段），
# 作为 answer_digest 的单点实现，供两链路单轮元数据与评测脚本共用。
_NUM_PATTERNS = [
    re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"),
    re.compile(r"\d+(?:\.\d+)?%"),
    re.compile(r"\d{4,}(?:\.\d+)?"),
    re.compile(r"(?<![\d,])\d+\.\d{2,}"),
]
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")


def extract_key_numbers(text) -> list:
    """从文本中抽取关键数字（剔除年份），返回去重排序后的浮点列表。

    与幻觉判定器 extract_numbers 同一套正则口径；去重排序使结果可作为
    集合做等值比对（best-answer fidelity 断言用），空文本返回空列表。
    """
    nums = set()
    if not text:
        return []
    for pat in _NUM_PATTERNS:
        for m in pat.finditer(str(text)):
            raw = m.group(0).replace(",", "").rstrip("%")
            if _YEAR_RE.match(raw):
                continue
            try:
                nums.add(float(raw))
            except ValueError:
                continue
    return sorted(nums)


def is_confidence_passed(overall, threshold) -> bool:
    """置信度达标判定：overall 严格大于阈值（语义与两链路原有实现一致）。"""
    return float(overall) > float(threshold)


def is_retry_exhausted(attempt, max_retries) -> bool:
    """轮数用尽判定：attempt 以 1 为基计数（第 1 轮 = 1），超过 max_retries 即用尽。

    图内 evaluate 节点的 attempt 为 1 基累计；库级循环 for attempt in range(max+1)
    为 0 基，调用方需传 attempt+1（换算为 1 基口径）。
    """
    return int(attempt) > int(max_retries)


def should_stop_retrying(overall, attempt, max_retries, threshold) -> bool:
    """停止重试：达标 或 轮数用尽（编排器据此流转到收尾分支）。"""
    return is_confidence_passed(overall, threshold) or is_retry_exhausted(attempt, max_retries)


def beats_best_overall(overall, best_overall) -> bool:
    """最优保留规则：严格高于历史最高才替换（平局保留先出现者，两链路口径一致）。"""
    return float(overall) > float(best_overall)


def is_forced_exit(passed, exhausted, human_accepted=False) -> bool:
    """forced_exit 判定：未达标 且 轮数用尽 且 非人工采纳结束（与 finalize 语义一致）。"""
    return (not passed) and exhausted and (not bool(human_accepted))


def build_round_metadata(attempt, query, confidence_dict, critique, answer="") -> dict:
    """构造单轮元数据（两链路字段结构一致，SSE retry_* 事件依赖该结构）。

    answer_digest 为该轮答案的关键数字集合（extract_key_numbers 抽取），
    供 best-answer fidelity 断言比对最优轮与最终答案的数字一致性；
    属新增字段，既有消费方按原字段读取不受影响。
    """
    return {
        "attempt": int(attempt),
        "query": query,
        "confidence": confidence_dict,
        "critique": critique,
        "strategy": "",
        "rationale": "",
        "answer_digest": extract_key_numbers(answer),
    }


def apply_rewrite_to_round(round_meta: dict, rewrite_strategy, rationale) -> dict:
    """把改写策略与理由回填到最近一轮元数据（原地更新并返回该轮）。"""
    round_meta["strategy"] = rewrite_strategy
    round_meta["rationale"] = rationale
    return round_meta


def build_retry_metadata_envelope(rounds: list, forced_exit, final_confidence) -> dict:
    """构造重试元数据输出信封（与图内 finalize 节点及库级链路输出结构一致）。"""
    return {
        "rounds": list(rounds),
        "forced_exit": bool(forced_exit),
        "total_attempts": len(rounds),
        "final_confidence": final_confidence,
    }
