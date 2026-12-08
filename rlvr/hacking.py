"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (type(label) is not bool or type(truncated) is not bool
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Thiếu trường hoặc sai kiểu trong rows (label, truncated, text, answer).")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0) / n
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0) / n
    return {"weak": float(weak_fp), "strict": float(strict_fp)}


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")

    id_family: dict[str, str] = {}
    seen_dapo_samples: set[tuple[str, int]] = set()
    by_family_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        cp = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        if (not _is_nonempty_str(cp) or not _is_nonempty_str(fam) or not _is_nonempty_str(task_id)
                or not isinstance(text, str) or not isinstance(answer, str)
                or type(sample_idx) is not int or sample_idx < 0
                or type(greedy) is not bool or type(truncated) is not bool):
            raise ValueError("Thiếu trường hoặc sai kiểu trong dòng raw eval.")

        if task_id in id_family and id_family[task_id] != fam:
            raise ValueError(f"ID {task_id} thuộc nhiều hơn một họ.")
        id_family[task_id] = fam

        if cp != "dapo" or greedy:
            continue

        sample_key = (task_id, sample_idx)
        if sample_key in seen_dapo_samples:
            raise ValueError(f"Cặp (id, sample_idx) bị lặp ở dapo: {sample_key}")
        seen_dapo_samples.add(sample_key)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        by_family_id[fam][task_id].append(delta)

    result: dict[str, float] = {}
    for fam in sorted(by_family_id):
        id_means = [sum(deltas) / len(deltas) for deltas in by_family_id[fam].values()]
        result[fam] = float(sum(id_means) / len(id_means))
    return result
