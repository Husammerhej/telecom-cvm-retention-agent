import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def build_retention_offer(row: pd.Series) -> str:
    """Map subscriber risk signals to a practical CVM retention action."""
    if row["complaints_last_90d"] >= 2:
        return "Priority Care Callback + Service Credit"
    if row["late_payments"] >= 2:
        return "Flexible Billing Plan / Payment Reminder"
    if row["usage_drop_pct"] <= -30:
        return "Targeted Data Bonus / Bundle Refresh"
    if row["days_since_last_recharge"] >= 20:
        return "Win-Back Recharge Match Offer"
    return "Loyalty Discount / Plan Check-in"


def train_and_score(data_path: str = "telecom_churn_data.csv") -> None:
    """Train baseline and XGBoost churn models, compute revenue at risk, and export CVM queue."""
    df = pd.read_csv(data_path)

    feature_cols = [
        "tenure_months",
        "plan_type",
        "arpu_usd",
        "data_usage_gb",
        "usage_drop_pct",
        "complaints_last_90d",
        "late_payments",
        "days_since_last_recharge",
    ]
    target_col = "churn"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_cols = [c for c in feature_cols if c != "plan_type"]
    categorical_cols = ["plan_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # 1. Baseline model: Logistic Regression
    baseline_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    base_probs = baseline_pipe.predict_proba(X_test)[:, 1]
    print(
        f"Baseline (LogReg) -> ROC-AUC: {roc_auc_score(y_test, base_probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_test, base_probs):.4f}"
    )

    # 2. Primary model: XGBoost on encoded features
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    feature_names = numeric_cols + list(
        preprocessor.named_transformers_["cat"].get_feature_names_out(["plan_type"])
    )

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(X_train_enc, y_train)

    xgb_probs = xgb_model.predict_proba(X_test_enc)[:, 1]
    xgb_preds = (xgb_probs >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, xgb_probs)
    pr_auc = average_precision_score(y_test, xgb_probs)
    print(f"XGBoost           -> ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")
    print("\nClassification Report (XGBoost @ 0.5 threshold):")
    print(classification_report(y_test, xgb_preds, digits=3))

    # 3. Revenue at Risk & CVM prioritization on test set
    scored = X_test.copy()
    scored["customer_id"] = df.loc[X_test.index, "customer_id"].values
    scored["actual_churn"] = y_test.values
    scored["churn_prob"] = np.round(xgb_probs, 4)
    scored["revenue_at_risk_usd"] = np.round(scored["churn_prob"] * scored["arpu_usd"], 2)
    scored["recommended_offer"] = scored.apply(build_retention_offer, axis=1)

    # Optional SHAP top driver per subscriber
    if HAS_SHAP:
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_test_enc)
        top_idx = np.argmax(np.abs(shap_values), axis=1)
        scored["top_risk_driver"] = [feature_names[i] for i in top_idx]
    else:
        importances = xgb_model.feature_importances_
        top_driver = feature_names[int(np.argmax(importances))]
        scored["top_risk_driver"] = top_driver

    scored = scored.sort_values("revenue_at_risk_usd", ascending=False)
    queue_cols = [
        "customer_id",
        "plan_type",
        "arpu_usd",
        "churn_prob",
        "revenue_at_risk_usd",
        "top_risk_driver",
        "recommended_offer",
        "complaints_last_90d",
        "usage_drop_pct",
    ]
    scored[queue_cols].to_csv("cvm_priority_list.csv", index=False)
    xgb_model.save_model("xgb_churn_model.json")

    top_20_pct = max(int(len(scored) * 0.2), 1)
    captured_rev = scored.iloc[:top_20_pct]["revenue_at_risk_usd"].sum()
    total_rev = scored["revenue_at_risk_usd"].sum()

    metrics = {
        "baseline_roc_auc": round(float(roc_auc_score(y_test, base_probs)), 4),
        "xgb_roc_auc": round(float(roc_auc), 4),
        "xgb_pr_auc": round(float(pr_auc), 4),
        "top_20_pct_revenue_at_risk_share": round(float(captured_rev / max(total_rev, 1e-6)), 4),
        "shap_enabled": HAS_SHAP,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved cvm_priority_list.csv | Top 20% Revenue at Risk share: {metrics['top_20_pct_revenue_at_risk_share']:.2%}")
    print("Saved xgb_churn_model.json and metrics.json")


if __name__ == "__main__":
    train_and_score()