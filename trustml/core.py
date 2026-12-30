"""Training, evaluation and trustworthy prediction. The API and dashboard both use this."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.covariance import LedoitWolf
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
ALPHA = 0.10           # conformal target: 90% coverage
MIN_CONFIDENCE = 0.90  # fixed policy, not tuned on test data
CLASSES = ["malignant", "benign"]

def load_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target

def ece(y, p, bins=10):
    """Expected calibration error for the predicted class."""
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5).astype(int) == y
    ids = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((ids == b).mean() * abs(correct[ids == b].mean() - conf[ids == b].mean())
                     for b in np.unique(ids)))

def scores(y, p):
    return {"accuracy": accuracy_score(y, p >= 0.5), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p), "ece": ece(y, p)}

def train(folder=ARTIFACTS):
    X, y = load_data()
    # 60% train, 20% threshold setting, 20% untouched test
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)
    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=42)}
    cv = {n: float(cross_val_score(m, X_tr, y_tr, cv=5, scoring="neg_log_loss").mean() * -1)
          for n, m in candidates.items()}
    best = min(cv, key=cv.get)
    # Calibrate only if it lowers cross-validated log loss on the training data
    options = {"none": candidates[best]}
    for method in ("sigmoid", "isotonic"):
        options[method] = CalibratedClassifierCV(candidates[best], method=method, cv=5)
    cal_cv = {n: float(-cross_val_score(o, X_tr, y_tr, cv=5, scoring="neg_log_loss").mean())
              for n, o in options.items()}
    method = min(cal_cv, key=cal_cv.get)
    model = options[method].fit(X_tr, y_tr)

    # Split conformal: how unlikely can the true class be on held-out data?
    probs = model.predict_proba(X_cal)
    nonconformity = 1 - probs[np.arange(len(y_cal)), y_cal]
    level = min(1.0, np.ceil((len(y_cal) + 1) * (1 - ALPHA)) / len(y_cal))
    qhat = float(np.quantile(nonconformity, level, method="higher"))

    # Out-of-distribution: Mahalanobis distance from the training data
    scaler = StandardScaler().fit(X_tr)
    cov = LedoitWolf().fit(scaler.transform(X_tr))
    ood_limit = float(np.quantile(cov.mahalanobis(scaler.transform(X_cal)), 0.99, method="higher"))

    bundle = {"model": model, "scaler": scaler, "cov": cov, "qhat": qhat, "ood_limit": ood_limit,
              "features": list(X.columns), "reference": X_tr, "examples": X_te}

    # Evaluation on the test split only
    p = model.predict_proba(X_te)[:, 1]
    raw = clone(candidates[best]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    results = [decide(bundle, row) for row in X_te.to_dict("records")]
    accepted = np.array([not r["abstain"] for r in results])
    correct = (p >= 0.5).astype(int) == y_te.to_numpy()
    order = np.argsort(-np.maximum(p, 1 - p))
    frac_pos, mean_pred = calibration_curve(y_te, p, n_bins=8)
    shifted = X_te * 1.8  # synthetic stress test, not real outside data
    metrics = {
        "model": best, "cv_log_loss": cv, "calibration": method, "calibration_cv_log_loss": cal_cv,
        "rows": {"train": len(X_tr), "calibration": len(X_cal), "test": len(X_te)},
        "raw": scores(y_te, raw), "calibrated": scores(y_te, p),
        "conformal_coverage": float(np.mean([CLASSES[t] in r["prediction_set"] for t, r in zip(y_te, results)])),
        "selective_coverage": float(accepted.mean()),
        "selective_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "ood_flag_rate_test": float(np.mean([r["out_of_distribution"] for r in results])),
        "ood_flag_rate_shifted": float(np.mean([r["out_of_distribution"] for r in
                                                (decide(bundle, row) for row in shifted.to_dict("records"))])),
        "reliability": {"predicted": mean_pred.tolist(), "observed": frac_pos.tolist()},
        "risk_coverage": {"coverage": (np.arange(1, len(p) + 1) / len(p)).tolist(),
                          "error": (np.cumsum(~correct[order]) / np.arange(1, len(p) + 1)).tolist()}}
    Path(folder).mkdir(exist_ok=True)
    joblib.dump(bundle, Path(folder) / "model.joblib")
    (Path(folder) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return bundle, metrics

def load(folder=ARTIFACTS):
    """Only load model files you created yourself: joblib can run code."""
    if not (Path(folder) / "model.joblib").exists():
        raise FileNotFoundError("No model found. Run: python -m trustml.train")
    return (joblib.load(Path(folder) / "model.joblib"),
            json.loads((Path(folder) / "metrics.json").read_text()))

def decide(bundle, features):
    """One prediction with calibrated probability, uncertainty, OOD check and abstention."""
    missing = set(bundle["features"]) - set(features)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    row = pd.DataFrame([features])[bundle["features"]].astype(float)
    if not np.isfinite(row.to_numpy()).all() or (row.to_numpy() < 0).any():
        raise ValueError("Features must be finite, non-negative numbers")
    probs = bundle["model"].predict_proba(row)[0]
    confidence = float(probs.max())
    pred_set = [c for c, pr in zip(CLASSES, probs) if 1 - pr <= bundle["qhat"]]
    distance = float(bundle["cov"].mahalanobis(bundle["scaler"].transform(row))[0])
    reasons = []
    if distance > bundle["ood_limit"]:
        reasons.append("Input is unlike the training data")
    if len(pred_set) != 1:
        reasons.append("Conformal set does not single out one class")
    if confidence < MIN_CONFIDENCE:
        reasons.append(f"Confidence is below {MIN_CONFIDENCE:.0%}")
    p = np.clip(probs, 1e-12, 1)
    return {"prediction": CLASSES[int(probs.argmax())], "probability_benign": float(probs[1]),
            "confidence": confidence, "entropy": float(-(p * np.log2(p)).sum()),
            "prediction_set": pred_set, "distance": distance, "distance_limit": bundle["ood_limit"],
            "out_of_distribution": distance > bundle["ood_limit"],
            "abstain": bool(reasons), "reasons": reasons}

def drift(reference, batch):
    """Population Stability Index per feature. Above 0.25 is a common drift warning."""
    if len(batch) < 50:
        raise ValueError("Drift check needs at least 50 rows")
    missing = set(reference.columns) - set(batch.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    out = {}
    for col in reference.columns:
        edges = np.unique(np.quantile(reference[col], np.linspace(0, 1, 11)))[1:-1]
        share = lambda s: np.clip(np.bincount(np.searchsorted(edges, s), minlength=len(edges) + 1) / len(s), 1e-4, None)
        a, b = share(reference[col]), share(batch[col].astype(float))
        out[col] = float(((b - a) * np.log(b / a)).sum())
    return out
