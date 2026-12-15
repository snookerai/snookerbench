"""Classification counts with fixed denominators, including incomplete runs."""
try:
    from .dataset import LABELS
except ImportError:
    from dataset import LABELS


def score(records, predictions):
    keys = [r["key"] for r in LABELS]
    matrix = {actual: {guess: 0 for guess in keys + ["missing"]} for actual in keys}
    correct = completed = 0
    for row in records:
        actual = row["truth_label"]
        if actual not in matrix:
            raise ValueError("unknown truth label")
        prediction = predictions.get(row["id"])
        guessed = prediction["label"] if prediction else "missing"
        if guessed not in keys + ["missing"]:
            raise ValueError("unknown prediction label")
        matrix[actual][guessed] += 1
        completed += int(prediction is not None)
        correct += int(actual == guessed)
    per_class = {}
    for key in keys:
        tp = matrix[key][key]
        support = sum(matrix[key].values())
        guessed_count = sum(matrix[actual][key] for actual in keys)
        precision = tp / guessed_count if guessed_count else 0.0
        recall = tp / support if support else 0.0
        per_class[key] = dict(total=support, correct=tp, predicted=guessed_count,
            missing=matrix[key]["missing"], precision=precision, recall=recall,
            f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    overhead = "standard_overhead"
    return dict(total=len(records), completed=completed, correct=correct, missing=len(records) - completed,
        incorrect=completed - correct, accuracy=correct / len(records) if records else None,
        completed_accuracy=correct / completed if completed else None,
        coverage=completed / len(records) if records else None,
        macro_f1=sum(r["f1"] for r in per_class.values()) / len(keys), per_class=per_class, confusion=matrix,
        standard_overhead=dict(true_positive=matrix[overhead][overhead],
            false_positive=sum(matrix[a][overhead] for a in keys if a != overhead),
            false_negative=sum(v for k, v in matrix[overhead].items() if k not in {overhead, "missing"}),
            missing_positive=matrix[overhead]["missing"],
            precision=per_class[overhead]["precision"], recall=per_class[overhead]["recall"]))
