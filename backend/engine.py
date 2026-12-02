"""WinGo analysis engine: frequency baseline + scikit-learn model.

These are experimental classifiers, not reliable forecasts of random draws.
"""
from collections import Counter
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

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

def model_assessment(history, key):
    labels = LABELS[key]
    recent = history[:30]
    long = history[:100]
    a, b = _distribution(recent, key, labels), _distribution(long, key, labels)
    scores = {x: 0.65 * a[x] + 0.35 * b[x] for x in labels}
    pick = max(labels, key=scores.get)
    return {"prediction": pick, "scores": scores, "sample_size": len(long),
            "method": "recency-weighted frequency baseline"}

def _feature_vector(past_chronological, key):
    """Features for predicting the next record using only already-seen records."""
    labels = LABELS[key]
    values = [str(row[key]) for row in past_chronological]
    recent = values[-30:]
    features = []
    # Last ten outcomes, encoded by the fixed category order.
    index = {label: i for i, label in enumerate(labels)}
    for offset in range(1, 11):
        features.append(index.get(values[-offset], -1) if len(values) >= offset else -1)
    # Rolling frequency features at three horizons.
    for window in (10, 30, 100):
        sample = values[-window:]
        denom = max(1, len(sample))
        features.extend(sample.count(label) / denom for label in labels)
    # Current run length, capped to keep feature scale stable.
    streak = 0
    if values:
        for value in reversed(values):
            if value != values[-1]:
                break
            streak += 1
    features.append(min(streak, 20) / 20.0)
    features.append(min(len(values), 100) / 100.0)
    return features

def model_agent(history, key):
    """RandomForestClassifier trained on chronological, past-only examples."""
    labels = LABELS[key]
    chronological = list(reversed(history[:100]))
    if len(chronological) < 25:
        # Do not fabricate a model result when there is too little history.
        return {"prediction": "INSUFFICIENT DATA", "scores": {},
                "sample_size": len(chronological), "method": "scikit-learn RandomForest (needs 25+ records)"}

    x_train, y_train = [], []
    # Each training row predicts the next observed result from its past only.
    for target_index in range(10, len(chronological)):
        past = chronological[:target_index]
        x_train.append(_feature_vector(past, key))
        y_train.append(str(chronological[target_index][key]))

    if len(x_train) < 15 or len(set(y_train)) < 2:
        return {"prediction": "INSUFFICIENT DATA", "scores": {},
                "sample_size": len(chronological), "method": "scikit-learn RandomForest (insufficient training diversity)"}

    model = RandomForestClassifier(
        n_estimators=60,
        max_depth=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    model.fit(np.asarray(x_train, dtype=float), np.asarray(y_train))
    probabilities = model.predict_proba(np.asarray([_feature_vector(chronological, key)], dtype=float))[0]
    scores = {label: 0.0 for label in labels}
    for label, probability in zip(model.classes_, probabilities):
        scores[str(label)] = float(probability)
    pick = max(labels, key=lambda label: scores[label])
    return {"prediction": pick, "scores": scores, "sample_size": len(chronological),
            "training_samples": len(x_train), "method": "scikit-learn RandomForestClassifier"}

def _walk_forward(rows, key):
    chronological = list(reversed(rows[:100]))
    if len(chronological) < 31:
        return {"tested": 0, "assessment_hits": 0, "agent_hits": 0,
                "baseline": round(1 / len(LABELS[key]), 4)}
    ah = gh = tested = 0
    # Test only the latest 20 unseen rounds to keep API response time practical.\n    start_index = max(30, len(chronological) - 20)\n    for i in range(start_index, len(chronological)):
        past = list(reversed(chronological[:i]))
        actual = str(chronological[i][key])
        if model_assessment(past, key)["prediction"] == actual:
            ah += 1
        sklearn_result = model_agent(past, key)
        if sklearn_result["prediction"] == actual:
            gh += 1
        tested += 1
    return {
        "tested": tested,
        "assessment_hits": ah,
        "agent_hits": gh,
        "assessment_accuracy": round(ah / tested, 4),
        "agent_accuracy": round(gh / tested, 4),
        "baseline": round(1 / len(LABELS[key]), 4),
    }

def analyze(rows):
    output = {}
    for key in ("color", "number", "size"):
        a, b = model_assessment(rows, key), model_agent(rows, key)
        test = _walk_forward(rows, key)
        agree = a["prediction"] == b["prediction"] and a["prediction"] not in ("INSUFFICIENT DATA",)
        enough = test["tested"] >= 20
        best = max(test.get("assessment_accuracy", 0), test.get("agent_accuracy", 0))
        above_baseline = best > test["baseline"]
        combined = a["prediction"] if agree and enough and above_baseline else "NO CLEAR SIGNAL"
        output[key] = {
            "ai_1": a,
            "ai_2": b,
            "combined": combined,
            "agreement": agree,
            "walk_forward": test,
            "note": "Agreement is not proof of an edge. Historical performance may not persist.",
        }
    return {
        "records_used": min(len(rows), 100),
        "models": output,
        "disclaimer": "Experimental statistical analysis only. WinGo outcomes may be random or platform-controlled; no prediction is guaranteed.",
    }
