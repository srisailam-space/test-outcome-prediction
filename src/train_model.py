"""Train and compare PASS/FAIL classifiers. Run from the repo root: python src/train_model.py"""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["voltage_v", "current_ma", "temperature_c", "response_time_ms", "noise_db"]
TARGET = "result"


def build_models():
    # Imputer and scaler are inside the pipeline so they learn from training data only (no data leakage)
    return {
        "Logistic Regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Random Forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))]),
    }


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "test_data.csv")
    X, y = df[FEATURES], (df[TARGET] == "FAIL").astype(int)    # 1 = FAIL
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    rows, fig_axes = [], plt.subplots(1, 2, figsize=(10, 4))
    fig, axes = fig_axes
    models = build_models()
    for ax, (name, pipe) in zip(axes, models.items()):
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="f1")
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rows.append({"model": name, "cv_f1": round(cv_f1.mean(), 3),
                     "test_precision": round(precision_score(y_te, pred), 3),
                     "test_recall": round(recall_score(y_te, pred), 3),
                     "test_f1": round(f1_score(y_te, pred), 3)})
        ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["PASS", "FAIL"], ax=ax)
        ax.set_title(name)
    plt.tight_layout(); plt.savefig(out / "confusion_matrices.png", dpi=120); plt.close()

    results = pd.DataFrame(rows)
    results.to_csv(out / "model_comparison.csv", index=False)
    print(results.to_string(index=False))

    rf = models["Random Forest"]
    pd.Series(rf.named_steps["model"].feature_importances_, index=FEATURES).sort_values().plot.barh(
        title="Random Forest feature importance", figsize=(6, 3.5))
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=120); plt.close()
    joblib.dump(rf, out / "random_forest_model.joblib")
    print("Saved results to outputs/")


if __name__ == "__main__":
    main()
