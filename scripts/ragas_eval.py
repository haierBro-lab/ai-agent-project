"""
Ragas 质量评估脚本（Day 17 M2）
==================================

底层逻辑：
    Day 16 做的是「系统可不可用」的可观测（retry/circuit/semaphore/status），
    Day 17 做的是「系统产出质量好不好」的可观测（faithfulness/relevancy/precision）。
    两者合起来才是生产级 Agent 的 SLO 基础：
        - 可用性（uptime）——Day 16 的抓手
        - 质量（quality score）——Day 17 的抓手

抓手（三指标）：
    1. Faithfulness          —— 回答有没有瞎编？（response 和 retrieved_contexts 的一致性）
    2. ResponseRelevancy     —— 回答切题吗？（原 AnswerRelevancy，v0.4 改名）
    3. LLMContextPrecisionWithReference —— 检索到的 context 质量如何？（用 reference 做锚）

为什么用 WithReference 而不是 WithoutReference？
    手写 golden set 正好有 reference 答案，WithReference 更准（用 reference 做 ground truth）。
    没有 reference 的场景才用 WithoutReference（LLM 自己判断相关性，噪声更大）。

NaN 处理（官方不给方案，自己兜底）：
    Faithfulness 抽不出 claims 时（response 太短或全是风格化修辞）返回 NaN。
    ResponseRelevancy 在 embedding 失败时也可能 NaN。
    策略：保留原始 NaN 到 DataFrame，报告时单独统计「有效样本数」+「NaN 率」，
          不用 fillna 覆盖（fillna 会污染平均值）。

运行：
    cd D:/ai_project2/agent-learning/ai-agent-project
    ./.venv/Scripts/python.exe scripts/ragas_eval.py

产出：
    data/ragas_report.json —— 评估报告（每样本分数 + 聚合指标 + NaN 统计）
    Langfuse UI            —— 按 trace_id 回写的分数（若 LANGFUSE_ENABLED=true）
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台 UTF-8
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app import config
from app.core import tracing


# ============================================================
# 配置
# ============================================================
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
_DATASET_PATH = _PROJECT_ROOT / "data" / "eval_dataset.jsonl"
_REPORT_PATH = _PROJECT_ROOT / "data" / "ragas_report.json"

# Ragas 默认用 OpenAI。本项目同时支持 OPENAI_BASE_URL 自定义（兼容代理）。
_EVAL_LLM_MODEL = "gpt-4o-mini"       # 评估用小模型，省钱；需要强能力可换 gpt-4o
_EVAL_EMBED_MODEL = "text-embedding-3-small"


# ============================================================
# 数据加载
# ============================================================

def load_dataset(path: pathlib.Path) -> list[dict[str, Any]]:
    """加载手写 golden set。每行一个 JSON，字段对齐 Ragas SingleTurnSample。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到评估数据集：{path}")

    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no} JSON 解析失败：{e}") from e

    print(f"[dataset] 加载 {len(samples)} 条样本")
    return samples


# ============================================================
# Ragas 评估
# ============================================================

def build_ragas_components():
    """
    构造 Ragas 所需的 LLM + Embeddings 包装器。

    v0.4+ API：
        - LangchainLLMWrapper：包装任何 LangChain LLM（这里用 ChatOpenAI）
        - LangchainEmbeddingsWrapper：包装任何 LangChain Embeddings
    为什么不用新的 llm_factory？
        项目已有 langchain_openai 依赖，复用更干净；llm_factory 需要额外抽象。
    """
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    if not config.OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY 未配置，Ragas 评估需要真实的 LLM/Embedding 服务。"
            "请先在 .env 中设置 OPENAI_API_KEY。"
        )

    chat = ChatOpenAI(
        model=_EVAL_LLM_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        temperature=0,  # 评估必须可复现，temperature=0
    )
    emb = OpenAIEmbeddings(
        model=_EVAL_EMBED_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
    )
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(emb)


def run_evaluation(samples: list[dict[str, Any]]):
    """跑 Ragas 评估，返回 pandas DataFrame。"""
    from ragas import evaluate, SingleTurnSample, EvaluationDataset
    from ragas.metrics import (
        Faithfulness,
        ResponseRelevancy,
        LLMContextPrecisionWithReference,
    )

    llm_wrapper, emb_wrapper = build_ragas_components()

    # v0.4+ 推荐用 SingleTurnSample + EvaluationDataset
    # 字段映射：
    #   user_input         → 用户问题
    #   response           → Agent 生成的答案（本项目的 draft）
    #   retrieved_contexts → 检索到的上下文片段列表（本项目的 research_data 拆分）
    #   reference          → 参考答案（手写 golden）
    ragas_samples = [
        SingleTurnSample(
            user_input=s["user_input"],
            response=s["response"],
            retrieved_contexts=s["retrieved_contexts"],
            reference=s.get("reference"),
        )
        for s in samples
    ]
    dataset = EvaluationDataset(samples=ragas_samples)

    # 底层逻辑：
    #   LLMContextPrecisionWithReference 硬依赖 reference 字段（ground truth 做锚）。
    #   --from-db 模式评估线上真实 task 时没有 golden answer，这个指标要动态跳过，
    #   否则 Ragas 在 validate_required_columns 阶段就会抛 ValueError 让整批失败。
    #   faithfulness/response_relevancy 不需要 reference，任何场景都可用。
    has_any_reference = any(s.get("reference") for s in samples)
    metrics = [
        Faithfulness(llm=llm_wrapper),
        ResponseRelevancy(llm=llm_wrapper, embeddings=emb_wrapper),
    ]
    if has_any_reference:
        metrics.append(LLMContextPrecisionWithReference(llm=llm_wrapper))
    else:
        print("[ragas] 检测到 reference 缺失，跳过 LLMContextPrecisionWithReference")

    print(f"[ragas] 开始评估 {len(ragas_samples)} 样本 × {len(metrics)} 指标...")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        # show_progress=True,   # v0.4 已是默认行为
    )
    df = result.to_pandas()
    print(f"[ragas] 评估完成，DataFrame shape={df.shape}")
    return df


# ============================================================
# 报告生成 + Langfuse 回写
# ============================================================

def summarize(df) -> dict[str, Any]:
    """
    聚合 DataFrame 为报告。

    关键：NaN 单独统计，不参与平均值计算（pandas mean 默认 skipna=True 已经这样做了，
    但我们要显式暴露「有效率」指标让评审看到）。
    """
    metric_cols = [c for c in df.columns if c in {
        "faithfulness", "answer_relevancy", "response_relevancy",
        "llm_context_precision_with_reference",
    }]

    aggregates: dict[str, Any] = {}
    for col in metric_cols:
        series = df[col]
        valid = series.dropna()
        aggregates[col] = {
            "mean": float(valid.mean()) if len(valid) else None,
            "min": float(valid.min()) if len(valid) else None,
            "max": float(valid.max()) if len(valid) else None,
            "valid_count": int(len(valid)),
            "nan_count": int(series.isna().sum()),
            "valid_rate": float(len(valid) / len(series)) if len(series) else 0.0,
        }
    return aggregates


def write_report(df, aggregates: dict[str, Any], dataset: list[dict[str, Any]]) -> None:
    """落报告到 data/ragas_report.json。"""
    rows = df.to_dict(orient="records")
    # NaN → None（JSON 不支持 NaN，标准做法）
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                r[k] = None

    # 把 task_id 对齐回每行（DataFrame 默认不保留自定义 id）
    for i, r in enumerate(rows):
        if i < len(dataset):
            r["task_id"] = dataset[i].get("task_id")

    report = {
        "dataset_size": len(dataset),
        "aggregates": aggregates,
        "rows": rows,
    }
    _REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[report] 已写入 {_REPORT_PATH}")


def push_scores_to_agent_runs(df, dataset: list[dict[str, Any]]) -> int:
    """
    把每样本的「聚合质量分」回写到 agent_runs.quality_score（writer 行）。

    聚合策略（可替换）：三指标等权平均；任一 NaN 则该指标按 0.5 保底计入。
    选 writer 行是因为 draft 是「最能代表最终产出」的节点；
    researcher 偏中间产物，reviewer 偏评分，不适合挂总分。

    :return: 成功更新的 agent_runs 行数
    """
    from sqlalchemy import select, update
    from app.database import SessionLocal
    from app.models import AgentRun

    metric_cols = [c for c in df.columns if c in {
        "faithfulness", "response_relevancy", "answer_relevancy",
        "llm_context_precision_with_reference",
    }]
    if not metric_cols:
        return 0

    updated = 0
    with SessionLocal() as db:
        for i, sample in enumerate(dataset):
            task_id = sample.get("task_id")
            if task_id is None:
                continue
            row = df.iloc[i]

            # 聚合分：NaN → 0.5 保底避免整样本失效
            vals = []
            for col in metric_cols:
                v = row[col]
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    vals.append(0.5)
                else:
                    vals.append(float(v))
            if not vals:
                continue
            agg = sum(vals) / len(vals)

            # UPDATE writer 行；没有真实跑过的 task 本步 no-op（return 0）
            stmt = (
                update(AgentRun)
                .where(AgentRun.task_id == task_id, AgentRun.agent_name == "writer")
                .values(quality_score=agg)
            )
            result = db.execute(stmt)
            updated += result.rowcount

        db.commit()
    print(f"[db] 更新 agent_runs.quality_score 共 {updated} 行")
    return updated


def push_scores_to_langfuse(df, dataset: list[dict[str, Any]]) -> int:
    """
    把分数按 trace_id 回写 Langfuse。NaN 跳过不回写（避免 UI 里出现 NaN 噪音）。

    :return: 成功回写的 score 条数
    """
    if not tracing.is_available():
        print("[langfuse] 未启用，跳过分数回写")
        return 0

    metric_cols = [c for c in df.columns if c in {
        "faithfulness", "answer_relevancy", "response_relevancy",
        "llm_context_precision_with_reference",
    }]

    pushed = 0
    for i, sample in enumerate(dataset):
        task_id = sample.get("task_id")
        if task_id is None:
            continue
        trace_id = tracing.trace_id_for_task(task_id)
        if trace_id is None:
            continue

        row = df.iloc[i]
        for col in metric_cols:
            val = row[col]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            if tracing.record_quality_score(trace_id, col, float(val)):
                pushed += 1

    tracing.flush()
    print(f"[langfuse] 回写 {pushed} 条 score")
    return pushed


# ============================================================
# Main
# ============================================================

def load_samples_from_db(task_ids: list[int]) -> list[dict[str, Any]]:
    """
    从 DB 动态抽一条 task 的真实产出，构造 Ragas 样本。

    为什么保留这条路径？
        手写 golden set 是「离线质量回归」，task_id 是编造的；
        而真实线上 task 跑完后也应该能做质量评估（reference 缺失时
        faithfulness/relevancy 两项仍然可用，LLMContextPrecision 会 skip/NaN）。

    字段映射：
        user_input         := task.topic + requirements（Agent 看到的提示）
        response           := article.draft（写作产出）
        retrieved_contexts := article.research_data 按段落拆
        reference          := None（真实 task 没有 ground truth，从 UI 接收方反馈时再补）
    """
    from app.database import SessionLocal
    from app.models import Task

    samples: list[dict[str, Any]] = []
    with SessionLocal() as db:
        for tid in task_ids:
            t = db.get(Task, tid)
            if t is None or t.article is None:
                print(f"[db] task_id={tid} 未找到或无 article，跳过")
                continue
            a = t.article
            if not a.draft:
                print(f"[db] task_id={tid} draft 为空，跳过（可能还没跑完）")
                continue
            # research_data 按双换行/段落切；为空时退化为单段 topic
            research = a.research_data or t.topic
            ctxs = [p.strip() for p in str(research).split("\n\n") if p.strip()] or [str(research)]
            samples.append({
                "task_id": tid,
                "user_input": f"为{t.platform}平台写一篇关于『{t.topic}』的内容。要求：{t.requirements or '无'}",
                "response": a.draft,
                "retrieved_contexts": ctxs[:8],   # 截断避免 context 过长，评估更稳
                "reference": None,
            })
    print(f"[db] 从 DB 构造 {len(samples)} 条样本")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-db", type=str, default=None,
        help="从 DB 取真实 task 产出（逗号分隔 task_id，如 10,11）；缺省则读手写 golden set",
    )
    args = parser.parse_args()

    if args.from_db:
        task_ids = [int(x) for x in args.from_db.split(",") if x.strip()]
        dataset = load_samples_from_db(task_ids)
        if not dataset:
            print("[main] 没有可评估样本，退出")
            return 1
    else:
        dataset = load_dataset(_DATASET_PATH)
    df = run_evaluation(dataset)
    aggregates = summarize(df)

    print("\n========== 聚合报告 ==========")
    for metric, stats in aggregates.items():
        print(
            f"  {metric:45s} mean={stats['mean']} "
            f"valid={stats['valid_count']}/{stats['valid_count']+stats['nan_count']}"
        )

    write_report(df, aggregates, dataset)
    push_scores_to_agent_runs(df, dataset)
    push_scores_to_langfuse(df, dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
