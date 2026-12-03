""""WinGo experimental models trained on up to 500 settled historical results.

All validation is chronological (past-only). Random outcomes cannot be predicted
reliably; scores are model rankings, not guaranteed probabilities.
"""
from collections import Counter
from math import log
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

LABELS = {
    "color": ["Red", "Green", "Violet"],
    "number": [str(i) for i in range(10)],
    "size": ["Small", "Big"],
}
HISTORY_LIMIT = None  # No fixed training-history cap; feature windows remain bounded.


def classify(n: int) -> dict[str, Any]:
    color = "Violet" if n in (0, 5) else ("Green" if n in (1, 3, 7, 9) else "Red")
    return {"number": str(n), "color": color, "size": "Big" if n >= 5 else "Small"}


def _distribution(history, key, labels, alpha=0.75):
    counts = Counter(str(row[key]) for row in history)
    total = sum(counts.values())
    return {label: (counts[label] + alpha) / (total + alpha * len(labels)) for label in labels}


def _features(past_chronological, key):
    """Causal feature set: every feature uses only results before the target."""
    labels = LABELS[key]
    values = [str(row[key]) for row in past_chronological]
    index = {label: i for i, label in enumerate(labels)}
    features = []

    # Recent sequence and lagged outcomes.
    for offset in range(1, 21):
        features.append(index.get(values[-offset], -1) if len(values) >= offset else -1)

    # Multi-scale frequencies, recent-vs-long-term changes and momentum.
    for window in (5, 10, 20, 30, 50, 100, 250, 500):
        sample = values[-window:]
        denom = max(1, len(sample))
        features.extend(sample.count(label) / denom for label in labels)

    # Transition profile after the latest observed label, using historical pairs.
    transition = Counter()
    latest = values[-1] if values else None
    for i in range(len(values) - 1):
        if values[i] == latest:
            transition[values[i + 1]] += 1
    total_transition = sum(transition.values())
    features.extend(transition[label] / max(1, total_transition) for label in labels)

    # Streak length, repeat/alternation rates and distribution entropy.
    streak = 0
    if values:
        for value in reversed(values):
            if value != values[-1]:
                break
            streak += 1
    features.append(min(streak, 30) / 30.0)

    for window in (10, 30, 100):
        sample = values[-window:]
        pairs = list(zip(sample, sample[1:]))
        denom = max(1, len(pairs))
        features.append(sum(a == b for a, b in pairs) / denom)
        features.append(sum(a != b for a, b in pairs) / denom)

    counts = Counter(values[-100:])
    total = max(1, sum(counts.values()))
    entropy = -sum((n / total) * log(n / total) for n in counts.values() if n)
    features.append(entropy / max(1e-9, log(len(labels))))

    # Data volume lets models distinguish short from mature history.
    features.extend((min(len(values), 500) / 500.0, min(len(values), 100) / 100.0))
    return features


def _training_data(history, key):
    chronological = list(reversed(history))
    x_train, y_train = [], []
    # Begin learning after 5 settled results. Early lag features are padded,
    # while rolling windows naturally use whatever history is available.
    for target_index in range(5, len(chronological)):
        x_train.append(_features(chronological[:target_index], key))
        y_train.append(str(chronological[target_index][key]))
    return chronological, np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=str)


def _fit_predict(model_class, history, key, model_name, **kwargs):
    labels = LABELS[key]
    chronological, x_train, y_train = _training_data(history, key)
    distinct_labels = len(set(y_train.tolist()))
    if len(chronological) < 8 or len(x_train) < 3:
        return {
            "prediction": "INSUFFICIENT DATA", "scores": {},
            "sample_size": len(chronological), "training_samples": len(x_train),
            "distinct_training_labels": distinct_labels,
            "training_stage": "collecting",
            "method": model_name + " (starts after 8 settled results and 3 past-only training samples)",
        }
    model = model_class(**kwargs)
    try:
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(np.asarray([_features(chronological, key)], dtype=float))[0]
    except (ValueError, TypeError) as exc:
        return {
            "prediction": "INSUFFICIENT DATA", "scores": {},
            "sample_size": len(chronological), "training_samples": len(x_train),
            "distinct_training_labels": distinct_labels, "training_stage": "training_error",
            "method": model_name + " training skipped safely: " + str(exc)[:180],
        }
    scores = {label: 0.0 for label in labels}
    for label, probability in zip(model.classes_, probabilities):
        scores[str(label)] = float(probability)
    sample_count = len(chronological)
    stage = ("early" if sample_count < 20 else
             "growing" if sample_count < 50 else
             "established" if sample_count < 200 else "mature")
    return {
        "prediction": max(labels, key=lambda label: scores[label]),
        "scores": scores, "sample_size": sample_count,
        "training_samples": len(x_train), "distinct_training_labels": distinct_labels,
        "training_stage": stage,
        "method": model_name + " · retrained from all available settled history (up to 500)",
        "confidence_note": "Early-stage model; treat scores cautiously." if sample_count < 50 else "Chronological validation is still required; scores are not guarantees.",
    }


def model_assessment(history, key):
    labels = LABELS[key]
    windows = (20, 50, 100, 250, 500)
    weights = (0.30, 0.25, 0.20, 0.15, 0.10)
    available = [(w, weight) for w, weight in zip(windows, weights) if history[:w]]
    weight_total = sum(weight for _, weight in available) or 1.0
    scores = {label: 0.0 for label in labels}
    for window, weight in available:
        distribution = _distribution(history[:window], key, labels)
        for label in labels:
            scores[label] += (weight / weight_total) * distribution[label]
    return {
        "prediction": max(labels, key=lambda label: scores[label]),
        "scores": scores, "sample_size": len(history),
        "method": "AI 1: multi-window Bayesian frequency + recency weighting",
        "windows": [min(w, len(history)) for w, _ in available],
    }


def model_random_forest(history, key):
    return _fit_predict(
        RandomForestClassifier, history, key, "AI 2: RandomForest temporal-pattern model",
        n_estimators=18, max_depth=5, min_samples_leaf=3, max_features="sqrt",
        random_state=42, n_jobs=1,
    )


def model_extra_trees(history, key):
    return _fit_predict(
        ExtraTreesClassifier, history, key, "AI 3: ExtraTrees temporal-pattern model",
        n_estimators=20, max_depth=5, min_samples_leaf=3, max_features="sqrt",
        random_state=43, n_jobs=1,
    )


def model_direct_result(history, key):
    """AI 4: transition and multi-window pattern analysis over up to 500 records."""
    labels = LABELS[key]
    chronological = list(reversed(history))
    if len(chronological) < 2:
        return {"prediction": "INSUFFICIENT DATA", "scores": {}, "sample_size": len(chronological),
                "method": "AI 4: direct history transition + frequency"}
    latest = str(history[0][key])
    transition = Counter()
    weighted_transition = Counter()
    for i in range(len(chronological) - 1):
        if str(chronological[i][key]) == latest:
            nxt = str(chronological[i + 1][key])
            if nxt in labels:
                transition[nxt] += 1
                # Recent matching transitions receive a little more influence.
                weighted_transition[nxt] += (i + 1) / max(1, len(chronological))
    total = sum(weighted_transition.values())
    long_freq = _distribution(history, key, labels)
    recent_freq = _distribution(history[:50], key, labels)
    scores = {}
    for label in labels:
        trans_score = ((weighted_transition[label] + 0.5) /
                       (total + 0.5 * len(labels))) if total else long_freq[label]
        scores[label] = 0.45 * trans_score + 0.35 * recent_freq[label] + 0.20 * long_freq[label]
    return {
        "prediction": max(labels, key=lambda label: scores[label]), "scores": scores,
        "sample_size": len(history),
        "matching_transitions": sum(transition.values()),
        "method": "AI 4: 500-history transition + recent/long frequency",
        "input_source": "shared settled-history feed",
    }


def _walk_forward(rows, key):
    chronological = list(reversed(rows))
    baseline = round(1 / len(LABELS[key]), 4)
    if len(chronological) < 8:
        return {"tested": 0, "baseline": baseline, "note": "Collecting: walk-forward checks begin once 8 settled records are available."}
    hits = {"ai_1": 0, "ai_2": 0, "ai_3": 0, "ai_4": 0}
    # Last 6 outcomes are held out; each prediction sees only earlier results.
    # Keep validation bounded so a 500-record live API response completes within frontend timeouts.
    start_index = max(8, len(chronological) - 6)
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
    tested = len(chronological) - start_index
    result = {"tested": tested, "baseline": baseline}
    for name, count in hits.items():
        result[name + "_hits"] = count
        result[name + "_accuracy"] = round(count / tested, 4) if tested else 0.0
    return result


def analyze(rows):
    history = rows
    output = {}
    for key in ("color", "number", "size"):
        models = {
            "ai_1": model_assessment(history, key),
            "ai_2": model_random_forest(history, key),
            "ai_3": model_extra_trees(history, key),
            "ai_4": model_direct_result(history, key),
        }
        test = _walk_forward(history, key)
        predictions = [models[name]["prediction"] for name in ("ai_1", "ai_2", "ai_3", "ai_4")]
        valid = [p for p in predictions if p in LABELS[key]]
        vote_counts = Counter(valid)
        majority = [(label, count) for label, count in vote_counts.items() if count >= 2]
        # Prefer consensus. If there is no 2+ vote, rank valid models by
        # walk-forward accuracy; before tests exist, use the model's own score.
        combined = majority[0][0] if len(majority) == 1 else None
        combined_method = "majority consensus" if combined is not None else "best tested accuracy / provisional model score"
        if combined is None and valid:
            tested = int(test.get("tested", 0))
            eligible = [name for name in ("ai_1", "ai_2", "ai_3", "ai_4") if models[name]["prediction"] in LABELS[key]]
            if tested:
                def rank_model(name):
                    accuracy = test.get(name + "_accuracy")
                    score = (models[name].get("scores") or {}).get(models[name]["prediction"], 0.0)
                    return (float(accuracy) if accuracy is not None else -1.0, float(score), name == "ai_4")
                winner = max(eligible, key=rank_model) if eligible else None
            else:
                winner = max(eligible, key=lambda name: ((models[name].get("scores") or {}).get(models[name]["prediction"], 0.0), name == "ai_4"), default=None)
            if winner:
                combined = models[winner]["prediction"]
                combined_method += " · " + winner
        combined = combined or "INSUFFICIENT DATA"
        output[key] = {
            **models,
            "direct_result": models["ai_4"]["prediction"],
            "history_feed": {"records_sent": len(history), "source": "shared settled-history feed", "same_feed_for_all_models": True},
            "combined": combined, "combined_method": combined_method, "agreement": len(majority) == 1,
            "walk_forward": test,
            "note": "All models use the same all archived settled results settled results; validation is chronological and not a future guarantee.",
        }
    return {
        "records_used": len(history),
        "history_feed": {"records_sent": len(history), "source": "shared settled history", "same_feed_for_all_models": True},
        "models": output,
        "disclaimer": "Experimental statistical analysis only. WinGo outcomes may be random or platform-controlled; no prediction is guaranteed.",
    }
