"""WinGo historical analysis engine. Descriptive only; no outcome is guaranteed."""
from collections import Counter, defaultdict
from typing import Any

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
    return {"prediction": pick, "scores": scores, "sample_size": len(long), "method": "recency-weighted frequency"}

def model_agent(history, key):
    labels = LABELS[key]
    recent = history[:30]
    mid = history[30:70]
    long = history[:100]
    d1, d2, d3 = (_distribution(x, key, labels) for x in (recent, mid, long))
    # Conditional transition: among observed transitions from the latest state,
    # count the next older-to-newer state. Fall back smoothly to base frequencies.
    trans = Counter()
    if history:
        current = str(history[0][key])
        for newer, older in zip(history[:-1], history[1:]):
            if str(older[key]) == current:
                trans[str(newer[key])] += 1
    denom = sum(trans.values()) + len(labels)
    scores = {
        x: 0.45*d1[x] + 0.25*d2[x] + 0.20*d3[x] + 0.10*(trans[x]+1)/denom
        for x in labels
    }
    pick = max(labels, key=scores.get)
    return {"prediction": pick, "scores": scores, "sample_size": len(long), "method": "rolling windows + conditional transition"}

def _walk_forward(rows, key):
    chronological = list(reversed(rows[:100]))
    if len(chronological) < 31:
        return {"tested": 0, "assessment_hits": 0, "agent_hits": 0, "baseline": round(1/len(LABELS[key]), 4)}
    ah = gh = tested = 0
    for i in range(30, len(chronological)):
        past = list(reversed(chronological[:i]))
        actual = str(chronological[i][key])
        if model_assessment(past, key)["prediction"] == actual: ah += 1
        if model_agent(past, key)["prediction"] == actual: gh += 1
        tested += 1
    return {"tested": tested, "assessment_hits": ah, "agent_hits": gh,
            "assessment_accuracy": round(ah/tested, 4),
            "agent_accuracy": round(gh/tested, 4),
            "baseline": round(1/len(LABELS[key]), 4)}

def analyze(rows):
    output = {}
    for key in ("color", "number", "size"):
        a, b = model_assessment(rows, key), model_agent(rows, key)
        test = _walk_forward(rows, key)
        agree = a["prediction"] == b["prediction"]
        enough = test["tested"] >= 20
        best = max(test.get("assessment_accuracy", 0), test.get("agent_accuracy", 0))
        above_baseline = best > test["baseline"]
        combined = a["prediction"] if agree and enough and above_baseline else "NO CLEAR SIGNAL"
        output[key] = {
            "ai_1": a, "ai_2": b, "combined": combined,
            "agreement": agree, "walk_forward": test,
            "note": "Agreement is not proof of an edge. Historical performance may not persist."
        }
    return {"records_used": min(len(rows), 100), "models": output,
            "disclaimer": "Experimental historical analysis only. WinGo outcomes may be random or platform-controlled; no prediction is guaranteed."}
