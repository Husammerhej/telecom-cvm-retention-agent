import numpy as np
import pandas as pd


def generate_telecom_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic telecom subscriber data for churn & CVM modeling."""
    np.random.seed(seed)

    # 1. Core subscriber attributes
    customer_id = [f"SUB_{i:05d}" for i in range(1, n_samples + 1)]
    tenure_months = np.random.randint(1, 61, size=n_samples)
    plan_type = np.random.choice(
        ["Prepaid", "Postpaid_Basic", "Postpaid_Premium"],
        size=n_samples,
        p=[0.50, 0.35, 0.15],
    )

    # Monthly Average Revenue Per User (ARPU) in USD based on plan tier
    arpu = np.where(
        plan_type == "Prepaid",
        np.random.normal(12, 4, n_samples),
        np.where(
            plan_type == "Postpaid_Basic",
            np.random.normal(25, 6, n_samples),
            np.random.normal(55, 12, n_samples),
        ),
    )
    arpu = np.clip(arpu, 3, 120).round(2)

    # Monthly data usage (GB) and recent usage trend (% change over last 2 months)
    data_usage_gb = np.clip(
        np.random.gamma(shape=2.5, scale=8, size=n_samples), 0.5, 150
    ).round(1)
    # Negative values indicate declining usage
    usage_drop_pct = np.clip(np.random.normal(-5, 25, n_samples), -90, 50).round(1)

    # Customer service & payment behavior signals
    complaints_last_90d = np.random.poisson(lam=0.6, size=n_samples)
    late_payments = np.where(
        plan_type == "Prepaid", 0, np.random.poisson(lam=0.4, size=n_samples)
    )
    days_since_last_recharge = np.where(
        plan_type == "Prepaid", np.random.randint(0, 45, n_samples), 0
    )

    # 2. Realistic churn probability logic (log-odds formulation)
    log_odds = (
        -2.2
        + 0.65 * complaints_last_90d
        + 0.55 * late_payments
        - 0.03 * tenure_months
        - 0.025 * usage_drop_pct  # Larger usage drop increases churn risk
        + 0.04 * days_since_last_recharge
        + np.where(
            plan_type == "Prepaid",
            0.35,
            np.where(plan_type == "Postpaid_Basic", 0.10, -0.30),
        )
        + np.random.normal(0, 0.3, n_samples)  # Natural behavioral noise
    )

    churn_prob = 1 / (1 + np.exp(-log_odds))
    churn = (np.random.rand(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "plan_type": plan_type,
            "arpu_usd": arpu,
            "data_usage_gb": data_usage_gb,
            "usage_drop_pct": usage_drop_pct,
            "complaints_last_90d": complaints_last_90d,
            "late_payments": late_payments,
            "days_since_last_recharge": days_since_last_recharge,
            "churn": churn,
        }
    )

    output_path = "telecom_churn_data.csv"
    df.to_csv(output_path, index=False)
    print(
        f"Saved {output_path} | Rows: {len(df)} | Churn Rate: {df['churn'].mean():.2%}"
    )
    return df


if __name__ == "__main__":
    generate_telecom_data()