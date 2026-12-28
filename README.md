# Telecom Churn & CVM Autonomous Retention Agent

An end-to-end Customer Value Management (CVM) prototype that combines churn scoring, revenue-at-risk prioritization, risk driver attribution, and a decision agent with **Human-in-the-Loop (HITL)** guardrails for high-value subscribers.

## Key Results (Synthetic Benchmark, 5,000 Subscribers)
- **Logistic Regression (Baseline):** ROC-AUC `0.7368` | PR-AUC `0.4240`
- **XGBoost:** ROC-AUC `0.7180` | PR-AUC `0.3839`
- **Commercial Concentration:** Top 20% of scored subscribers account for **45.26%** of total `Revenue at Risk`.
## Dashboard Preview
![AI Agent & HITL Approvals Dashboard](assets/hitl-ui.png)
## Architecture
1. `generate_data.py`: Generates synthetic telecom subscriber profiles (`arpu_usd`, `usage_drop_pct`, `complaints_last_90d`, `tenure_months`, `plan_type`).
2. `train_model.py`: Compares Logistic Regression vs. XGBoost, computes `revenue_at_risk_usd`, maps retention offers, and extracts top risk drivers (SHAP when available).
3. `decision_agent.py`: Routes low/medium-value cases to `Auto-Send` and high-value/high-complaint cases (`arpu_usd >= 40`, `revenue_at_risk_usd >= 20`, or `complaints_last_90d >= 3`) to `Human-in-the-Loop` with discount guardrails.
4. `app.py`: Gradio UI with **CVM Priority Queue** filtering and **AI Agent & HITL Approvals** audit updates (`agent_decisions.csv`).

## Quickstart
```bash
pip install -r requirements.txt
python generate_data.py
python train_model.py
python decision_agent.py
python app.py
