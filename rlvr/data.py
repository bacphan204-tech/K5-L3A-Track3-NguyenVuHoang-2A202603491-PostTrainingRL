"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import re
from statistics import mean

from rlvr.prompting import prompt_hash


_TOKEN = re.compile(r"[0-9]+|[()+*-]|[^\s]")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _passrate_counts(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of pass-rate rows.")
    counts = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid pass-rate row.")
        task_id, family, correct = (row.get(key) for key in ("id", "family", "c"))
        samples = row.get("n", 8)
        if (not isinstance(task_id, str) or not task_id or task_id in counts
                or not isinstance(family, str) or not family
                or type(correct) is not int or not 0 <= correct <= 8
                or type(samples) is not int or samples != 8):
            raise ValueError("Invalid or duplicate pass-rate row.")
        counts[task_id] = correct
    return counts


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Expected an expression string.")
    tokens = iter(_TOKEN.finditer(expr))
    current = next(tokens, None)

    def parse(min_precedence=1):
        nonlocal current
        if current is None:
            raise ValueError("Expected an integer or parenthesized expression.")
        token = current
        symbol = token[0]
        current = next(tokens, None)
        if symbol == "(":
            left = parse()
            if current is None or current[0] != ")":
                raise ValueError("Missing closing parenthesis.")
            current = next(tokens, None)
        else:
            negative = symbol == "-"
            if negative:
                if current is None or current.start() != token.end():
                    raise ValueError("A unary minus must touch its integer.")
                symbol = current[0]
                current = next(tokens, None)
            if not symbol.isascii() or not symbol.isdigit():
                raise ValueError("Expected an ASCII decimal integer.")
            left = symbol.lstrip("0") or "0"
            if negative and left != "0":
                left = "-" + left

        while current is not None:
            operator = current[0]
            precedence = _PRECEDENCE.get(operator, 0)
            if precedence < min_precedence:
                break
            current = next(tokens, None)
            right = parse(precedence + 1)
            if operator != "-" and left > right:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    try:
        result = parse()
    except RecursionError as error:
        raise ValueError("Expression nesting exceeds the parser limit.") from error
    if current is not None:
        raise ValueError("Unexpected token after expression.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list)):
        raise ValueError("Expected rows and held-out family names.")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("Invalid held-out family name.")
    heldout = set(heldout_families)
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid task row.")
        task_id, family, expr, prompt, split = (
            row.get(key) for key in ("id", "family", "expr", "prompt", "split")
        )
        if (not isinstance(task_id, str) or not task_id
                or not isinstance(family, str) or not family
                or not isinstance(expr, str) or not isinstance(prompt, list)
                or any(not isinstance(message, dict) for message in prompt)
                or not isinstance(split, str) or split not in _SPLIT_PRIORITY):
            raise ValueError("Invalid task fields.")
        if family in heldout:
            split = "heldout"
        elif split == "heldout":
            raise ValueError("Only held-out families may use the held-out split.")
        try:
            order = (task_id, _SPLIT_PRIORITY[split], json.dumps(row, ensure_ascii=False, sort_keys=True))
            fingerprint = expr_fingerprint(expr)
            digest = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid task {task_id}.") from error
        candidates.append((order, split, fingerprint, digest, row))

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_exprs, seen_prompts = set(), set(), set()
    for order, split, fingerprint, digest, row in sorted(candidates, key=lambda item: item[0]):
        task_id = order[0]
        if task_id in seen_ids or fingerprint in seen_exprs or digest in seen_prompts:
            continue
        seen_ids.add(task_id)
        seen_exprs.add(fingerprint)
        seen_prompts.add(digest)
        splits[split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Expected a probability and a positive group size.")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Invalid sampling parameters.")
    counts = _passrate_counts(passrates)
    eligible = sorted(
        (row for row in passrates if lo <= counts[row["id"]] <= hi),
        key=lambda row: (abs(counts[row["id"]] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Too few eligible tasks.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    families = defaultdict(deque)
    for row in eligible:
        families[row["family"]].append(row["id"])
    queues = deque(families[family] for family in sorted(families))
    selected = []
    while len(selected) < n:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    counts = _passrate_counts(passrates)
    zero_std_prob(0.0, G)
    if not isinstance(ids, list) or any(not isinstance(task_id, str) or task_id not in counts for task_id in ids):
        raise ValueError("Unknown or invalid task ID.")
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated task ID.")
    return mean(zero_std_prob(counts[task_id] / 8, G) for task_id in ids) if ids else 0.0
