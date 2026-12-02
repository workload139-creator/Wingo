"""WinGo research models trained on the same settled history window.

No model can guarantee outcomes for a random or platform-controlled draw.
"""
from collections import Counter
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

LABELS = {
    "color": ["Red", "Green", "Violet"],
    "number": [str(i) for i in range(10)],
    "size": ["Small", "Big"],
}


def classify(n: int) -> dict[str, Any]:
    color = "Violet" if n in (0, 5) else ("Green" if n in (1, 3, 7, 9) else "Red")
    return {"number": str(n), "color": color, "size": "Big" if n >= 5 else "Small"}


def _distribution(history, key, labels):
    counts = Counter(str(row[key]) for row in history)
    total = sum(counts.values())
    return {label: (counts[label] + 0.5) / (total + 0.5 * len(labels)) for label in labels}


def _features(past_chronological, key):
    labels = LABELS[key]
    values = [str(row[key]) for row in past_chronological]
    index = {label: i for i, label in enumerate(labels)}
    features = []
    for offset in range(1, 11):
        features.append(index.get(values[-offset], -1) if len(values) >= offset else -1)
    for window in (10, 30, 100):
        sample = values[-window:]
        denom = max(1, len(sample))
        features.extend(sample.count(label) / denom for label in labels)
    streak = 0
    if values:
        for value in reversed(values):
            if value != values[-1]:
                break
            streak += 1
    features.extend((min(streak, 20) / 20.0, min(len(values), 100) / 100.0))
    return features


def _training_data(history, key):
    chronological = list(reversed(history[:100]))
    x_train, y_train = [], []
    for target_index in range(10, len(chronological)):
        x_train.append(_features(chronological[:target_index], key))
        y_train.append(str(chronological[target_index][key]))
    return chronological, np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=str)


def _fit_predict(model_class, history, key, model_name, **kwargs):
    labels = LABELS[key]
    chronological, x_train, y_train = _training_data(history, key)
    if len(chronological) < 25 or len(x_train) < 15 or len(set(y_train.tolist())) < 2:
        return {"prediction": "INSUFFICIENT DATA", "scores": {}, "sample_size": len(chronological),
                "method": model_name + " (needs more history and label diversity)"}
    model = model_class(**kwargs)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(np.asarray([_features(chronological, key)], dtype=float))[0]
    scores = {label: 0.0 for label in labels}
    for label, probability in zip(model.classes_, probabilities):
        scores[str(label)] = float(probability)
    return {"prediction": max(labels, key=lambda label: scores[label]), "scores": scores,
            "sample_size": len(chronological), "training_samples": len(x_train), "method": model_name}


def model_assessment(history, key):
    labels = LABELS[key]
    recent = _distribution(history[:30], key, labels)
    long = _distribution(history[:100], key, labels)
    scores = {label: 0.65 * recent[label] + 0.35 * long[label] for label in labels}
    return {"prediction": max(labels, key=lambda label: scores[label]), "scores": scores,
            "sample_size": min(len(history), 100), "method": "AI 1: recency-weighted frequency"}


def model_random_forest(history, key):
    return _fit_predict(
        RandomForestClassifier, history, key, "AI 2: RandomForest",
        n_estimators=100, max_depth=4, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced_subsample", random_state=42, n_jobs=1,
    )


def model_extra_trees(history, key):
    return _fit_predict(
        ExtraTreesClassifier, history, key, "AI 3: ExtraTrees",
        n_estimators=100, max_depth=5, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced", random_state=43, n_jobs=1,
    )



def model_direct_result(history, key):
    """AI 4: independently scores next outcome from the full settled-history feed."""
    labels = LABELS[key]
    chronological = list(reversed(history[:500]))
    if not chronological:
        return {"prediction": "INSUFFICIENT DATA", "scores": {}, "sample_size": 0,
                "method": "AI 4: direct history transition + frequency"}
    latest = str(history[0][key])
    transition_weight = Counter()
    for i in range(len(chronological) - 1):
        if str(chronological[i][key]) == latest:
            nxt = str(chronological[i + 1][key])
            if nxt in labels:
                transition_weight[nxt] += (i + 1) / max(1, len(chronological))
    total_transition = sum(transition_weight.values())
    freq = _distribution(history[:500], key, labels)
    scores = {}
    for label in labels:
        transition_score = ((transition_weight[label] + 0.25) /
                            (total_transition + 0.25 * len(labels))) if total_transition else freq[label]
        scores[label] = 0.60 * transition_score + 0.40 * freq[label]
    return {
        "prediction": max(labels, key=lambda label: scores[label]),
        "scores": scores,
        "sample_size": min(len(history), 500),
        "matching_transitions": sum(1 for i in range(len(chronological) - 1)
                                    if str(chronological[i][key]) == latest),
        "method": "AI 4: direct 500-history transition + recency frequency",
        "input_source": "shared settled-history feed",
    }


def _walk_forward(rows, key):
    chronological = list(reversed(rows[:100]))
    baseline = round(1 / len(LABELS[key]), 4)
    if len(chronological) < 31:
        return {"tested": 0, "baseline": baseline}
    hits = {"ai_1": 0, "ai_2": 0, "ai_3": 0, "ai_4": 0, "all_agree": 0}
    tested = 0
    start_index = max(30, len(chronological) - 20)
    for i in range(start_index, len(chronological)):
        past = list(reversed(chronological[:i]))
        actual = str(chronological[i][key])
        predictions = {
            "ai_1": model_assessment(past, key)["prediction"],
            "ai_2": model_random_forest(past, key)["prediction"],
            "ai_3": model_extra_trees(past, key)["prediction"],
            "ai_4": model_direct_result(past, key)["prediction"],
        }
        for name, prediction in predictions.items():
            hits[name] += int(prediction == actual)
        if len(set(predictions.values())) == 1 and predictions["ai_1"] == actual:
            hits["all_agree"] += 1
        tested += 1
    return {
        "tested": tested,
        "ai_1_hits": hits["ai_1"], "ai_2_hits": hits["ai_2"], "ai_3_hits": hits["ai_3"], "ai_4_hits": hits["ai_4"],
        "ai_1_accuracy": round(hits["ai_1"] / tested, 4),
        "ai_2_accuracy": round(hits["ai_2"] / tested, 4),
        "ai_3_accuracy": round(hits["ai_3"] / tested, 4),
        "ai_4_accuracy": round(hits["ai_4"] / tested, 4),
        "baseline": baseline,
    }


def analyze(rows):
    output = {}
    for key in ("color", "number", "size"):
        a1 = model_assessment(rows, key)
        a2 = model_random_forest(rows, key)
        a3 = model_extra_trees(rows, key)
        a4 = model_direct_result(rows, key)
        test = _walk_forward(rows, key)
        predictions = [a1["prediction"], a2["prediction"], a3["prediction"], a4["prediction"]]
        enough = test["tested"] >= 20
        # Conservative gate: all four models must agree and at least one model
        # must beat the naive category baseline in chronological holdout tests.
        best_accuracy = max(test.get("ai_1_accuracy", 0), test.get("ai_2_accuracy", 0),
                            test.get("ai_3_accuracy", 0), test.get("ai_4_accuracy", 0))
        combined = predictions[0] if len(set(predictions)) == 1 and enough and best_accuracy > test["baseline"] else "NO CLEAR SIGNAL"
        output[key] = {
            "ai_1": a1, "ai_2": a2, "ai_3": a3, "ai_4": a4,
            "direct_result": a4["prediction"],
            "history_feed": {"records_sent": min(len(rows), 500), "source": "shared settled history", "same_feed_for_all_models": True},
            "combined": combined, "agreement": len(set(predictions)) == 1,
            "walk_forward": test,
            "note": "All four models use the same settled history feed. Historical accuracy is not a guarantee.",
        }
    return {
        "records_used": min(len(rows), 100),
        "history_feed": {"records_sent": min(len(rows), 500), "source": "shared settled history", "same_feed_for_all_models": True},
        "models": output,
        "disclaimer": "Experimental statistical analysis only. WinGo outcomes may be random or platform-controlled; no prediction is guaranteed.",
    }
