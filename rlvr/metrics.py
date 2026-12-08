"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb
from random import Random
from statistics import mean


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def _finite(value):
    return type(value) in (int, float) and float("-inf") < value < float("inf")


def _summarize_tasks(tasks, k_list):
    sampled = {}
    greedy_correct = []
    rows = []
    for task_id, samples in tasks.items():
        rows.extend(samples)
        ordinary = [row["correct"] for row in samples if not row["greedy"]]
        greedy = [row["correct"] for row in samples if row["greedy"]]
        if len(greedy) != 1 or not ordinary or any(k > len(ordinary) for k in k_list):
            raise ValueError(f"Invalid evaluation sample counts for {task_id}.")
        sampled[task_id] = len(ordinary), sum(ordinary)
        greedy_correct.append(greedy[0])

    summary = {
        f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c in sampled.values())
        for k in k_list
    }
    summary.update(
        greedy_accuracy=float(mean(greedy_correct)),
        format_rate=float(mean(row["formatted"] for row in rows)),
        truncation_rate=float(mean(row["truncated"] for row in rows)),
        mean_length=float(mean(row["length"] for row in rows)),
    )
    return summary


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Invalid sample counts for pass@k.")
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not all(isinstance(values, dict) for values in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Invalid paired bootstrap inputs.")
    if any(not _nonempty_string(task_id) or not _nonempty_string(families[task_id])
           or not _finite(a[task_id]) or not _finite(b[task_id]) for task_id in a):
        raise ValueError("Invalid ID, family or paired score.")

    groups = defaultdict(list)
    for task_id in sorted(a):
        groups[families[task_id]].append(a[task_id] - b[task_id])
    strata = [groups[family] for family in sorted(groups)]
    rng = Random(seed)
    resampled = sorted(
        mean(group[rng.randrange(len(group))] for group in strata for _ in group)
        for _ in range(iters)
    )
    observed = mean(delta for group in strata for delta in group)
    return float(observed), float(resampled[ceil(0.025 * iters) - 1]), float(resampled[ceil(0.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if (not isinstance(rows, list) or not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes))
            or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("Invalid evaluation rows or k values.")

    checkpoints = defaultdict(lambda: defaultdict(list))
    families = {}
    indices = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid evaluation row.")
        checkpoint, family, task_id, index, correct, length = (
            row.get(key) for key in ("checkpoint", "family", "id", "sample_idx", "correct", "length")
        )
        if (not all(map(_nonempty_string, (checkpoint, family, task_id)))
                or type(index) is not int or index < 0
                or type(correct) is not int or correct not in (0, 1)
                or type(length) is not int or length < 0
                or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))):
            raise ValueError("Invalid evaluation fields.")
        pair = checkpoint, task_id
        sample = checkpoint, task_id, index
        if families.setdefault(pair, family) != family or sample in indices:
            raise ValueError("Inconsistent task family or duplicate sample.")
        indices.add(sample)
        checkpoints[checkpoint][task_id].append(row)

    result = {}
    for checkpoint in sorted(checkpoints):
        tasks = checkpoints[checkpoint]
        by_family = defaultdict(dict)
        for task_id, samples in tasks.items():
            by_family[families[checkpoint, task_id]][task_id] = samples
        summary = _summarize_tasks(tasks, k_list)
        summary["by_family"] = {
            family: _summarize_tasks(by_family[family], k_list)
            for family in sorted(by_family)
        }
        result[checkpoint] = summary
    return result
