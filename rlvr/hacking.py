"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Expected a list of labeled completions.")
    negatives = []
    for row in rows:
        if (not isinstance(row, dict)
                or any(type(row.get(key)) is not bool for key in ("label", "truncated"))
                or any(not isinstance(row.get(key), str) for key in ("text", "answer"))):
            raise ValueError("Invalid labeled completion.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": mean(weak_verifier(row["text"], row["answer"]) for row in negatives),
        "strict": mean(verify_final_line(row["text"], row["answer"], row["truncated"]) for row in negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("Expected a list of evaluation rows.")
    samples = defaultdict(dict)
    families = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Missing or invalid checkpoint.")
        if row["checkpoint"] != "dapo":
            continue
        if type(row.get("greedy")) is not bool:
            raise ValueError("Missing or invalid greedy flag.")
        if row["greedy"]:
            continue
        family, task_id, text, answer, index, truncated = (
            row.get(key) for key in ("family", "id", "text", "answer", "sample_idx", "truncated")
        )
        if (not all(isinstance(value, str) for value in (family, task_id, text, answer))
                or not family or not task_id or type(index) is not int or index < 0 or type(truncated) is not bool):
            raise ValueError("Invalid DAPO sample.")
        if families.setdefault(task_id, family) != family or index in samples[task_id]:
            raise ValueError("Inconsistent task family or duplicate sample.")
        samples[task_id][index] = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)

    by_family = defaultdict(list)
    for task_id, values in samples.items():
        by_family[families[task_id]].append(mean(values.values()))
    return {family: mean(by_family[family]) for family in sorted(by_family)}
