"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b và families phải cùng tập ID khác rỗng.")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_delta = 0.0
    for task_id in sorted(a.keys()):
        if not _is_nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        va = a[task_id]
        vb = b[task_id]
        fam = families[task_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError(f"Giá trị của {task_id} phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ của {task_id} phải là str khác rỗng.")
        delta = float(va) - float(vb)
        by_family[fam].append((task_id, delta))
        total_delta += delta

    total_n = len(a)
    point = total_delta / total_n

    strata = [
        [delta for _, delta in sorted(items, key=lambda pair: pair[0])]
        for fam, items in sorted(by_family.items(), key=lambda pair: pair[0])
    ]

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in strata:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        means.append(acc / total_n)

    means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (point, means[lo_idx], means[hi_idx])


def _aggregate_subset(subset_rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for row in subset_rows:
        by_id[row["id"]].append(row)

    per_id_nc: list[tuple[int, int]] = []
    greedy_corrects: list[int] = []
    for task_id, id_rows in by_id.items():
        sampled = [r for r in id_rows if not r["greedy"]]
        greedy = [r for r in id_rows if r["greedy"]]
        per_id_nc.append((len(sampled), sum(r["correct"] for r in sampled)))
        greedy_corrects.append(greedy[0]["correct"])

    num_ids = len(by_id)
    total_rows = len(subset_rows)
    summary: dict[str, float] = {}
    for k in k_vals:
        summary[f"pass_at_{k}"] = sum(pass_at_k(n, c, k) for n, c in per_id_nc) / num_ids
    summary["greedy_accuracy"] = sum(greedy_corrects) / num_ids
    summary["format_rate"] = sum(1 for r in subset_rows if r["formatted"]) / total_rows
    summary["truncation_rate"] = sum(1 for r in subset_rows if r["truncated"]) / total_rows
    summary["mean_length"] = sum(r["length"] for r in subset_rows) / total_rows
    return summary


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list phải là dãy int dương khác rỗng.")
    k_vals: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if type(k) is not int or k < 1 or k in seen_k:
            raise ValueError(f"k_list chứa giá trị không hợp lệ hoặc trùng lặp: {k!r}")
        seen_k.add(k)
        k_vals.append(k)

    if not rows:
        return {}

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_greedy: dict[tuple[str, str], int] = defaultdict(int)
    pair_normal: dict[tuple[str, str], int] = defaultdict(int)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        cp = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not _is_nonempty_str(cp) or not _is_nonempty_str(fam) or not _is_nonempty_str(task_id):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (cp, task_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Cặp {pair} thuộc nhiều hơn một họ.")
        pair_family[pair] = fam
        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Trùng sample_idx={sample_idx} ở cặp {pair}.")
        pair_samples[pair].add(sample_idx)
        if greedy:
            pair_greedy[pair] += 1
        else:
            pair_normal[pair] += 1
        by_checkpoint[cp].append(row)

    max_k = max(k_vals)
    for pair in pair_family:
        if pair_greedy[pair] != 1:
            raise ValueError(f"Cặp {pair} phải có đúng một mẫu greedy.")
        if pair_normal[pair] < 1 or pair_normal[pair] < max_k:
            raise ValueError(f"Cặp {pair} có {pair_normal[pair]} mẫu thường, không đủ cho k={max_k}.")

    output: dict[str, dict] = {}
    for cp in sorted(by_checkpoint):
        cp_rows = by_checkpoint[cp]
        entry = _aggregate_subset(cp_rows, k_vals)
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for row in cp_rows:
            by_fam[row["family"]].append(row)
        entry["by_family"] = {
            fam: _aggregate_subset(by_fam[fam], k_vals)
            for fam in sorted(by_fam)
        }
        output[cp] = entry
    return output
