"""Independent churn decision study; run from repository root."""
import argparse
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score)
from data_loader import load_raw_data
from preprocessing import preprocess_data
from train import train_all_models

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offer-cost", type=float, default=50)
    p.add_argument("--retained-value", type=float, default=400,
                   help="Assumed incremental contribution per successfully retained customer")
    p.add_argument("--success-rate", type=float, default=.30)
    p.add_argument("--output", type=Path, default=Path("models/threshold_study.json"))
    a = p.parse_args()
    if a.offer_cost < 0 or a.retained_value < 0 or not 0 <= a.success_rate <= 1:
        p.error("Invalid financial assumptions")
    df = load_raw_data()
    if "customerID" in df:
        df = df.drop_duplicates(subset="customerID")
    train, rest = train_test_split(df, test_size=.4, stratify=df.Churn, random_state=42)
    cal, rest = train_test_split(rest, test_size=.75, stratify=rest.Churn, random_state=42)
    val, test = train_test_split(rest, test_size=2/3, stratify=rest.Churn, random_state=42)
    x, y, prep, _ = preprocess_data(train)
    xc, yc, _, _ = preprocess_data(cal, False, prep)
    xv, yv, _, _ = preprocess_data(val, False, prep)
    xt, yt, _, _ = preprocess_data(test, False, prep)
    models = train_all_models(x, y)
    def decision(y, prob, threshold):
        pred = prob >= threshold
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return {"threshold": float(threshold), "tn": int(tn), "fp": int(fp),
                "fn": int(fn), "tp": int(tp),
                "precision": precision_score(y, pred, zero_division=0),
                "recall": recall_score(y, pred, zero_division=0),
                "scenario_value": float(tp*a.success_rate*a.retained_value-(tp+fp)*a.offer_cost)}
    candidates = {}
    calibrators = {}
    for name, model in models.items():
        iso = IsotonicRegression(out_of_bounds="clip").fit(model.predict_proba(xc)[:,1], yc)
        calibrators[name] = iso
        prob = iso.predict(model.predict_proba(xv)[:,1])
        choices = [decision(yv, prob, t) for t in np.r_[np.linspace(0,1,101), 1.01]]
        candidates[name] = max(choices, key=lambda d: (d["scenario_value"], d["threshold"]))
    winner = max(candidates, key=lambda n: candidates[n]["scenario_value"])
    raw = models[winner].predict_proba(xt)[:,1]
    prob = calibrators[winner].predict(raw)
    report = {"assumptions": {"offer_cost": a.offer_cost, "retained_value": a.retained_value,
                              "success_rate": a.success_rate},
              "validation": candidates, "winner": winner,
              "test": {"average_precision": average_precision_score(yt, prob),
                       "roc_auc": roc_auc_score(yt, prob),
                       "brier_raw": brier_score_loss(yt, raw),
                       "brier_calibrated": brier_score_loss(yt, prob),
                       "default": decision(yt, prob, .5),
                       "optimised": decision(yt, prob, candidates[winner]["threshold"])},
              "note": "Scenario values are hypothetical, not measured treatment effects."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    joblib.dump({"model": models[winner], "preprocessor": prep,
                 "calibrator": calibrators[winner],
                 "threshold": candidates[winner]["threshold"]},
                a.output.parent / "calibrated_churn.joblib")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
