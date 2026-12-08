# -*- coding: utf-8 -*-
"""确定性计算工具（T2 calculator）的纯函数模块。

数字解析 + 三种计算 op（convert_unit / yoy / ratio），无 LLM、无 IO、无网络依赖。
所有函数失败时抛 ValueError(可读消息)，与既有工具的错误行为一致
（execute_tool 不吞异常，由上层转 HTTP 错误），不做静默兜底。

设计约束（对应 SPEC_T1_T2.md T2 节）：
- 精度：float + 显式 round（金额/百分比 2 位），不引入 Decimal；
  操作数来自年报文本，float64 精度足够。
- 单位：元/万元/亿元/万/亿/% 必须由文本显式给出或参数指定，
  不做单位自动推断（猜单位违反确定性原则）。
- formula 完整呈现计算过程，供人工复核时无需重算即可核验。
"""

import math
import re

# 货币单位 -> 相对"元"的倍率（万/亿 为 万元/亿元 的简写，语义一致）
_UNIT_SCALE = {
    "元": 1.0,
    "万": 1e4,
    "万元": 1e4,
    "亿": 1e8,
    "亿元": 1e8,
}

# 全角数字与符号 -> 半角（年报文本常见全角数字，统一转半角后再解析）
_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９．－＋，％　",
    "0123456789.-+,% ",
)

# 数字（可带负号、小数）+ 可选单位；单位分支长词在前，避免 "万元" 被 "万" 抢先匹配
_NUMBER_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(万元|亿元|元|万|亿|%)?$"
)


def parse_number(text) -> tuple[float, str | None]:
    """字符串 -> (值, 单位)。单位可能为 None（纯数字）或 "%"。

    支持形态：61522204989.35元 / 615.22亿 / 1,234.5万 / 21.6% / -5亿 /
    全角数字与全角逗号／全角百分号。无法解析时抛 ValueError(可读消息)。
    """
    if text is None:
        raise ValueError("操作数为空，无法解析")
    # 容忍 LLM 抽参直接给出数字类型的形态（确定性类型归一，非兜底逻辑）
    if isinstance(text, (int, float)):
        return float(text), None
    s = str(text).strip().translate(_FULLWIDTH_TRANS)
    # 去千分位逗号与空白（全角逗号已转为半角）
    s = s.replace(",", "").replace(" ", "")
    if not s:
        raise ValueError("操作数为空字符串，无法解析")
    m = _NUMBER_RE.match(s)
    if not m:
        raise ValueError(
            f"无法解析操作数 {text!r}：支持 元/万元/亿元/万/亿/% 单位、"
            f"负号、千分位逗号、全角数字"
        )
    return float(m.group(1)), m.group(2)


def _fmt_number(value: float) -> str:
    """结果格式化：round 2 位；整数值且绝对值 >= 1000 时千分位格式化，
    否则保留至多 2 位小数并去掉多余的尾零。"""
    rounded = round(value, 2)
    if rounded == int(rounded) and abs(rounded) >= 1000:
        return f"{int(rounded):,}"
    text = f"{rounded:.2f}".rstrip("0").rstrip(".")
    return text


def _align_currency(a_value: float, a_unit: str | None,
                    b_value: float, b_unit: str | None,
                    a_raw: str, b_raw: str) -> tuple[float, float, bool]:
    """同比/比率的单位对齐：两个操作数均为显式货币单位时按元对齐（确定性换算，
    非单位推断）；单位完全相同（含同为 None / 同为 %）时原样通过；
    其余混合形态（如 % 对元）抛 ValueError。

    返回 (a对齐值, b对齐值, 是否发生了换算)。
    """
    if a_unit in _UNIT_SCALE and b_unit in _UNIT_SCALE:
        if a_unit == b_unit:
            return a_value, b_value, False
        return (a_value * _UNIT_SCALE[a_unit],
                b_value * _UNIT_SCALE[b_unit], True)
    if a_unit == b_unit:
        return a_value, b_value, False
    raise ValueError(
        f"计算要求两个操作数单位一致或均为货币单位：{a_raw!r} vs {b_raw!r}"
    )


def convert_unit(operand: str, target_unit: str) -> dict:
    """单位换算：元 <-> 万元 <-> 亿元 双向。返回 {value, unit, formula}。"""
    if not target_unit:
        raise ValueError("convert_unit 缺少目标单位（target_unit）")
    target = str(target_unit).strip().translate(_FULLWIDTH_TRANS).replace(" ", "")
    if target not in _UNIT_SCALE:
        raise ValueError(f"不支持的目标单位 {target_unit!r}：仅支持 元/万元/亿元")
    value, unit = parse_number(operand)
    if unit not in _UNIT_SCALE:
        raise ValueError(
            f"无法换算：操作数 {operand!r} 缺少可识别的货币单位（元/万元/亿元）"
        )
    result = round(value * _UNIT_SCALE[unit] / _UNIT_SCALE[target], 2)
    if _UNIT_SCALE[target] == _UNIT_SCALE[unit]:
        # 源单位与目标单位相同：数值不变，避免 "× 10^0" 的无意义幂次展示
        formula = (f"{_fmt_number(value)} {unit} = {_fmt_number(result)} {target}"
                   f"（单位相同，数值不变）")
        return {"value": result, "unit": target, "formula": formula}
    # 换算方向决定乘除展示：向大单位（如 元->亿元）为除，向小单位为乘
    exponent = _UNIT_SCALE[target] / _UNIT_SCALE[unit]
    if exponent > 1:
        op_repr = f"÷ 10^{int(round(math.log10(exponent)))}"
    else:
        op_repr = f"× 10^{int(round(math.log10(1 / exponent)))}"
    formula = f"{_fmt_number(value)} {unit} {op_repr} = {_fmt_number(result)} {target}"
    return {"value": result, "unit": target, "formula": formula}


def yoy(current: str, base: str) -> dict:
    """同比：(本期 - 基期) / |基期| × 100%。

    边界：基期为 0 -> 抛 ValueError；基期为负 -> 按 |基期| 计算并在
    formula 中显式标注口径，把解释权交给生成与裁决环节。
    """
    cur_value, cur_unit = parse_number(current)
    base_value, base_unit = parse_number(base)
    cur_aligned, base_aligned, converted = _align_currency(
        cur_value, cur_unit, base_value, base_unit, current, base)
    if base_aligned == 0:
        raise ValueError("同比基期为 0，无法计算同比增速")
    rate = round((cur_aligned - base_aligned) / abs(base_aligned) * 100, 2)
    # 发生过跨单位换算时以元值展示，单位一致时回显原解析值，保证 formula 可核验
    if converted:
        cur_disp = f"{_fmt_number(cur_aligned)} 元"
        base_disp = f"{_fmt_number(base_aligned)} 元"
    else:
        unit_disp = cur_unit or ""
        cur_disp = f"{_fmt_number(cur_aligned)}{unit_disp}"
        base_disp = f"{_fmt_number(base_aligned)}{unit_disp}"
    # 负值加括号，避免 "a - -b" 的连号展示
    if base_aligned < 0:
        base_disp = f"({base_disp})"
    formula = f"({cur_disp} - {base_disp}) / |{base_disp}| × 100% = {_fmt_number(rate)}%"
    if base_aligned < 0:
        formula += "（注：基期为负，按 |基期| 计算，解读时请注意口径）"
    return {"value": rate, "unit": "%", "formula": formula}


def ratio(numerator: str, denominator: str) -> dict:
    """比率：A / B，输出百分比并附倍数。分母为 0 时抛 ValueError。"""
    a_value, a_unit = parse_number(numerator)
    b_value, b_unit = parse_number(denominator)
    a_aligned, b_aligned, converted = _align_currency(
        a_value, a_unit, b_value, b_unit, numerator, denominator)
    if b_aligned == 0:
        raise ValueError("比率计算的分母为 0，无法计算")
    percent = round(a_aligned / b_aligned * 100, 2)
    times = round(a_aligned / b_aligned, 4)
    if converted:
        a_disp = f"{_fmt_number(a_aligned)} 元"
        b_disp = f"{_fmt_number(b_aligned)} 元"
    else:
        unit_disp = a_unit or ""
        a_disp = f"{_fmt_number(a_aligned)}{unit_disp}"
        b_disp = f"{_fmt_number(b_aligned)}{unit_disp}"
    # 倍数保留 4 位小数（去尾零），与百分比的 2 位精度区分
    times_disp = f"{times:.4f}".rstrip("0").rstrip(".")
    formula = (f"{a_disp} / {b_disp} × 100% = {_fmt_number(percent)}%"
               f"（即 {times_disp} 倍）")
    return {"value": percent, "unit": "%", "formula": formula}


_OPS = {
    "convert_unit": convert_unit,
    "yoy": yoy,
    "ratio": ratio,
}


def calculate(op: str, operands: list, target_unit: str | None = None) -> dict:
    """统一入口：按 op 分发到具体计算，返回 {value, unit, formula}。

    operands 为字符串数字列表（单位解析责任收在本模块，Schema 用 string[]）。
    """
    if op not in _OPS:
        raise ValueError(f"不支持的计算类型 {op!r}：仅支持 {sorted(_OPS)}")
    if not isinstance(operands, (list, tuple)):
        raise ValueError("operands 必须是字符串数字列表")
    if op == "convert_unit":
        if len(operands) != 1:
            raise ValueError("convert_unit 需要恰好 1 个操作数")
        return convert_unit(operands[0], target_unit)
    if len(operands) != 2:
        raise ValueError(f"{op} 需要恰好 2 个操作数")
    return _OPS[op](operands[0], operands[1])
