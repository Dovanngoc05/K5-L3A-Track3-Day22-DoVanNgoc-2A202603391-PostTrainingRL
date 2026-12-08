"""Split tasks and calibrate offline group sampling."""

from collections import deque
import copy
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _validate_passrates(passrates: object) -> dict[str, int]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    by_id: dict[str, int] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("Thiếu hoặc sai trường id/family trong passrates.")
        if task_id in by_id:
            raise ValueError(f"ID bị trùng trong passrates: {task_id}")
        if not _is_strict_int(c) or not 0 <= c <= 8:
            raise ValueError(f"Giá trị c không hợp lệ cho {task_id}: {c}")
        if "n" in row and (not _is_strict_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"Trường n phải bằng 8 cho {task_id}.")
        by_id[task_id] = c
    return by_id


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
        raise TypeError("expr phải là chuỗi str.")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Biểu thức kết thúc bất ngờ.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng ')'.")
            pos += 1
            return inner
        start = pos
        if ch == "-":
            if pos + 1 >= n or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên ASCII.")
            pos += 1
        elif not ("0" <= ch <= "9"):
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
        while pos < n and "0" <= expr[pos] <= "9":
            pos += 1
        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Ký tự dư sau biểu thức tại vị trí {pos}: {expr[pos:]!r}")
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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, (str, bytes)) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families phải là tập tên họ.")
    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(fam)

    prepared: list[tuple[str, int, int, str, str, str, str, dict]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là chuỗi str.")
        fp = expr_fingerprint(expr)
        if (not isinstance(prompt, list) or not prompt
                or not all(isinstance(msg, dict) and isinstance(msg.get("content"), str)
                           and ("role" not in msg or _is_nonempty_str(msg["role"]))
                           for msg in prompt)):
            raise ValueError("prompt phải là danh sách message hợp lệ.")
        if split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {split!r}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError(f"Họ không thuộc heldout không được gán split={split!r}.")
            target_split = split
        try:
            p_hash = prompt_hash(prompt)
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa thành JSON chuẩn.") from exc
        prepared.append((
            task_id,
            _SPLIT_PRIORITY[target_split],
            _SPLIT_PRIORITY[split],
            canonical,
            target_split,
            p_hash,
            fp,
            row,
        ))

    prepared.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    for task_id, _, _, _, target_split, p_hash, fp, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(copy.deepcopy(row))

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải là số thực hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    pf = float(p)
    return float(pf ** G + (1.0 - pf) ** G)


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
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là số nguyên thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    _validate_passrates(passrates)

    if n == 0:
        return []

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Số dòng đủ điều kiện ({len(eligible)}) nhỏ hơn n ({n}).")

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, deque[str]] = {}
    for row in eligible:
        buckets.setdefault(row["family"], deque()).append(row["id"])

    active = [buckets[fam] for fam in sorted(buckets)]
    selected: list[str] = []
    while len(selected) < n:
        next_active: list[deque[str]] = []
        for q in active:
            if q and len(selected) < n:
                selected.append(q.popleft())
            if q:
                next_active.append(q)
        active = next_active
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách ID.")

    seen: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if task_id in seen:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in by_id:
            raise ValueError(f"ID không tồn tại trong passrates: {task_id}")
        seen.add(task_id)
        probs.append(zero_std_prob(by_id[task_id] / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
