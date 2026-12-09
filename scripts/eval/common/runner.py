# -*- coding: utf-8 -*-
"""执行器：/chat 臂批量推理（含 pass^k 同题重跑与超时重试）。

与 scripts/eval/agent_e2e_eval.py 的 _chat_answer/_run_one 同源：
复刻 Pipeline.answer_with_tools 的调用序列（processor 构造、ToolAgent 图、
retry_config 读取方式均与 /chat 完全一致），唯一差别是保留 contexts 供溯源判定。

repeat_k 语义（pass^k）：dataset 标注 repeat_k>0 的题连续执行 k 次（repeat_i
0..k-1，各自独立 session），供上层计算 pass^k（同题多跑成功率），区分
"稳定退化"与"随机波动"。
"""

import time


def chat_answer(pipeline, question: str, kind: str, session_id: str,
                resume: str | None = None):
    """复刻 Pipeline.answer_with_tools 的调用序列（原 agent_e2e_eval._chat_answer）。

    与 /chat 链路同源：processor 构造、ToolAgent 图、retry_config 读取方式
    均与 src/pipeline.py 的 answer_with_tools 一致（含 get_config().retry_loop）。
    resume 非 None 时为 human_review 挂起后的断点恢复（评测端自动裁决注入）。
    """
    from app.agent import ToolAgent
    from app.config import get_config

    processor = pipeline._new_single_question_processor()
    agent = ToolAgent(processor=processor, model=pipeline.run_config.answering_model)
    rl = get_config().retry_loop
    retry_config = {
        "enable": rl.enable,
        "max_retries": rl.max_retries,
        "threshold": rl.threshold,
        "eval_model": rl.eval_model,
        "rewrite_model": rl.rewrite_model,
        "human_review": rl.human_review,
        "human_review_timeout_seconds": rl.human_review_timeout_seconds,
    }
    return agent.answer(question, kind, session_id=session_id,
                        resume=resume, retry_config=retry_config)


def _auto_adjudicate(item_id: int, interrupt_round: int) -> str:
    """human_review 开启时的自动裁决桩（评测无人工介入，必须注入）。

    混合策略：首次挂起按题 id 奇偶分配（偶数 accept / 奇数 retry），
    使一次批量评测同时覆盖两条裁决路径；retry 后再次挂起统一 accept
    （保证评测终止，模拟人工"再给一次机会后采纳"的常见行为）。
    """
    if interrupt_round == 1 and item_id % 2 == 1:
        return "retry"
    return "accept"


def run_one(pipeline, item: dict, chat_question: str, session_id: str) -> dict:
    """单题走 /chat 臂一次，返回原始 record（超时类异常重试一次）。

    record 保留原始 question 与归一化后的 chat_question，含 answer/contexts/
    confidence/retry_metadata/tool_trace，失败记 error 与 traceback。
    human_review 开启时挂起由自动裁决桩恢复（混合策略，轨迹记入
    record["human_gate"]：挂起次数/逐次裁决/是否超时），供报告统计
    挂起率与裁决分布。
    """
    record = {
        "id": item["id"],
        "question": item["question"],
        "chat_question": chat_question,
        "ground_truth": item.get("ground_truth", ""),
        "kind": item.get("kind", "string"),
    }
    import traceback
    for attempt in range(2):
        try:
            answer_dict, contexts = chat_answer(
                pipeline, chat_question, record["kind"], session_id=session_id)
            # human_review 开启：挂起为预期行为，注入自动裁决桩直至完成；
            # 关闭时挂起即链路异常，仍按失败记录
            human_gate = {"suspended": False, "decisions": []}
            interrupt_round = 0
            while answer_dict.get("interrupted"):
                interrupt_round += 1
                if interrupt_round > 5:
                    # 保险上限：多轮 retry 挂起不收敛（理论不超 max_retries）
                    raise RuntimeError("自动裁决后仍反复挂起，超出保险上限")
                decision = _auto_adjudicate(item["id"], interrupt_round)
                human_gate["suspended"] = True
                human_gate["decisions"].append(decision)
                answer_dict, contexts = chat_answer(
                    pipeline, chat_question, record["kind"],
                    session_id=session_id, resume=decision)
            if human_gate["suspended"]:
                human_gate["attempts"] = interrupt_round
                record["human_gate"] = human_gate
            record["answer"] = str(answer_dict.get("final_answer", ""))
            record["contexts"] = contexts
            record["relevant_pages"] = answer_dict.get("relevant_pages", [])
            record["references"] = answer_dict.get("references", [])
            record["confidence"] = answer_dict.get("confidence")
            record["retry_metadata"] = answer_dict.get("retry_metadata")
            record["tool_trace"] = answer_dict.get("tool_trace", [])
            return record
        except Exception as err:
            is_timeout = "timeout" in f"{type(err).__name__}: {err}".lower()
            if attempt == 0 and is_timeout:
                print(f"[runner] 题 {record['id']} 超时，重试一次 ...")
                continue
            record["answer"] = ""
            record["contexts"] = []
            record["relevant_pages"] = []
            record["error"] = f"{type(err).__name__}: {err}"
            record["traceback"] = traceback.format_exc()
            print(f"[runner] 题 {record['id']} 失败: {err}")
            return record
    return record


def run_items(pipeline, items: list[dict], company_names: list[str],
              force_repeat: int = 0) -> list[dict]:
    """批量执行：逐题跑 /chat 臂，repeat_k>0 的题连跑 k 次（pass^k）。

    force_repeat>0 时无视 dataset 标注，全部题按该次数重跑（冒烟用）。
    返回 record 列表，含 repeat_i 字段（0 = 首跑，>0 = 重跑）。
    """
    records: list[dict] = []
    t0 = time.time()
    last_id = items[-1]["id"] if items else 0
    for item in items:
        from common.dataset import ensure_quoted_company  # 局部导入避免循环依赖

        chat_question = ensure_quoted_company(item["question"], company_names)
        k = force_repeat or item.get("repeat_k", 0) or 1
        k = max(1, int(k))
        for repeat_i in range(k):
            session_id = f"e2e-{item['id']}-r{repeat_i}"
            print(f"[runner] 题 {item['id']}/{last_id}（第 {repeat_i + 1}/{k} 次）: "
                  f"{chat_question[:50]}")
            t_q = time.time()
            rec = run_one(pipeline, item, chat_question, session_id)
            rec["duration_s"] = round(time.time() - t_q, 1)
            rec["repeat_i"] = repeat_i
            records.append(rec)
    print(f"[runner] 推理完成共 {len(records)} 条，耗时 {time.time() - t0:.1f} 秒")
    return records
