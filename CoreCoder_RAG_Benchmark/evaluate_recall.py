from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent


def contains_group(content: str, group: list[str]) -> bool:
    normalized = " ".join(content.lower().split())
    return all(" ".join(term.lower().split()) in normalized for term in group)


def main():
    parser = argparse.ArgumentParser(description="评测CoreCoder RAG召回率")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    cases = json.loads((ROOT / "eval_cases.json").read_text(encoding="utf-8"))
    id_map = json.loads((ROOT / "knowledge_base_ids.json").read_text(encoding="utf-8"))
    positives = [case for case in cases if case["question_type"] != "no_answer"]
    negatives = [case for case in cases if case["question_type"] == "no_answer"]
    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_rank = 0.0
    failures = []

    for case in positives:
        response = requests.post(
            f"{base_url}/v1/knowledge/search",
            json={"knowledge_base_id": id_map[case["knowledge_base_key"]], "query": case["query"], "top_k": max(args.top_k, 5)},
            timeout=60,
        )
        response.raise_for_status()
        items = response.json().get("items", [])
        ranks = []
        for group in case["relevant_groups"]:
            rank = next((index for index, item in enumerate(items, 1) if contains_group(item.get("content", ""), group)), None)
            if rank is not None:
                ranks.append(rank)
        first_rank = min(ranks) if ranks else None
        if first_rank:
            reciprocal_rank += 1 / first_rank
            for cutoff in hits:
                hits[cutoff] += int(first_rank <= cutoff)
        else:
            failures.append({"id": case["id"], "query": case["query"], "expected": case["relevant_groups"]})

    contaminated = 0
    for case in negatives:
        response = requests.post(
            f"{base_url}/v1/knowledge/search",
            json={"knowledge_base_id": id_map[case["knowledge_base_key"]], "query": case["query"], "top_k": args.top_k},
            timeout=60,
        )
        response.raise_for_status()
        contaminated += int(bool(response.json().get("items", [])))

    total = len(positives)
    print(f"正向问题: {total}  无答案/隔离问题: {len(negatives)}")
    for cutoff in (1, 3, 5):
        print(f"Hit@{cutoff}: {hits[cutoff] / total:.2%}")
    print(f"MRR: {reciprocal_rank / total:.4f}")
    print(f"无答案返回非空比例: {contaminated / len(negatives):.2%}")
    print(f"未命中问题数: {len(failures)}")
    if failures:
        (ROOT / "failed_cases.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        print("失败详情已写入 failed_cases.json")


if __name__ == "__main__":
    main()

# from __future__ import annotations
#
# import json
# from pathlib import Path
#
# import requests
#
#
# ROOT = Path(__file__).resolve().parent
# BASE_URL = "http://127.0.0.1:8000"
# TOP_K = 5
#
#
# def contains_group(
#     content: str,
#     group: list[str],
# ) -> bool:
#     """判断片段是否包含一组标准答案关键词。"""
#     content = " ".join(content.lower().split())
#
#     return all(
#         " ".join(term.lower().split()) in content
#         for term in group
#     )
#
#
# def percentile(
#     values: list[float],
#     ratio: float,
# ) -> float:
#     """计算简单百分位数。"""
#     values = sorted(values)
#     index = round((len(values) - 1) * ratio)
#     return values[index]
#
#
# def search(
#     knowledge_base_id: int,
#     query: str,
# ) -> list[dict]:
#     """调用知识库检索接口。"""
#     response = requests.post(
#         f"{BASE_URL}/v1/knowledge/search",
#         json={
#             "knowledge_base_id": knowledge_base_id,
#             "query": query,
#             "top_k": TOP_K,
#         },
#         timeout=60,
#     )
#
#     response.raise_for_status()
#     return response.json().get("items", [])
#
#
# def main() -> None:
#     cases = json.loads(
#         (ROOT / "eval_cases.json").read_text(
#             encoding="utf-8"
#         )
#     )
#
#     id_map = json.loads(
#         (
#             ROOT / "knowledge_base_ids.json"
#         ).read_text(encoding="utf-8")
#     )
#
#     positive_cases = [
#         case
#         for case in cases
#         if case["question_type"] != "no_answer"
#     ]
#
#     negative_cases = [
#         case
#         for case in cases
#         if case["question_type"] == "no_answer"
#     ]
#
#     hits = {1: 0, 3: 0, 5: 0}
#     reciprocal_rank = 0.0
#     relevant_scores = []
#     negative_scores = []
#     failures = []
#
#     # 正向问题测试
#     for case in positive_cases:
#         items = search(
#             id_map[case["knowledge_base_key"]],
#             case["query"],
#         )
#
#         first_rank = None
#         relevant_score = None
#
#         for rank, item in enumerate(items, start=1):
#             matched = any(
#                 contains_group(
#                     item.get("content", ""),
#                     group,
#                 )
#                 for group in case["relevant_groups"]
#             )
#
#             if matched:
#                 first_rank = rank
#                 relevant_score = float(
#                     item.get("score", 0.0)
#                 )
#                 break
#
#         if first_rank is not None:
#             reciprocal_rank += 1 / first_rank
#
#             for cutoff in hits:
#                 if first_rank <= cutoff:
#                     hits[cutoff] += 1
#
#             relevant_scores.append(relevant_score)
#         else:
#             failures.append(
#                 {
#                     "id": case["id"],
#                     "query": case["query"],
#                     "expected": case[
#                         "relevant_groups"
#                     ],
#                 }
#             )
#
#     # 无答案问题测试
#     negative_nonempty = 0
#
#     for case in negative_cases:
#         items = search(
#             id_map[case["knowledge_base_key"]],
#             case["query"],
#         )
#
#         if items:
#             negative_nonempty += 1
#             negative_scores.append(
#                 float(items[0].get("score", 0.0))
#             )
#
#     positive_total = len(positive_cases)
#     negative_total = len(negative_cases)
#
#     print(
#         f"正向问题: {positive_total}  "
#         f"无答案问题: {negative_total}"
#     )
#
#     for cutoff in (1, 3, 5):
#         print(
#             f"Hit@{cutoff}: "
#             f"{hits[cutoff] / positive_total:.2%}"
#         )
#
#     print(
#         "MRR: "
#         f"{reciprocal_rank / positive_total:.4f}"
#     )
#
#     print(
#         "无答案返回非空比例: "
#         f"{negative_nonempty / negative_total:.2%}"
#     )
#
#     print(f"未命中问题数: {len(failures)}")
#
#     print("\n相似度分数分布：")
#
#     if relevant_scores:
#         print(
#             "正确片段："
#             f"最小={min(relevant_scores):.4f}，"
#             f"P10={percentile(relevant_scores, 0.10):.4f}，"
#             f"中位数="
#             f"{percentile(relevant_scores, 0.50):.4f}，"
#             f"最大={max(relevant_scores):.4f}"
#         )
#     else:
#         print(
#             "正确片段：没有获取到任何有效分数，"
#             "请检查向量库中是否存在文档向量。"
#         )
#     if negative_scores:
#         print(
#             "无答案问题 Top1："
#             f"最小={min(negative_scores):.4f}，"
#             f"中位数="
#             f"{percentile(negative_scores, 0.50):.4f}，"
#             f"P90="
#             f"{percentile(negative_scores, 0.90):.4f}，"
#             f"最大={max(negative_scores):.4f}"
#         )
#
#     if failures:
#         (
#             ROOT / "failed_cases.json"
#         ).write_text(
#             json.dumps(
#                 failures,
#                 ensure_ascii=False,
#                 indent=2,
#             ),
#             encoding="utf-8",
#         )
#
#         print(
#             "失败详情已写入 failed_cases.json"
#         )
#
#
# if __name__ == "__main__":
#     main()