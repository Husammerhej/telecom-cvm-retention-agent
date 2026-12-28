import pandas as pd


def decide_for_subscriber(row: pd.Series, max_discount_pct: int = 20) -> dict:
    """Evaluate churn risk, guardrails, routing mode, and personalized CVM message."""
    arpu = float(row["arpu_usd"])
    risk_rev = float(row["revenue_at_risk_usd"])
    complaints = int(row.get("complaints_last_90d", 0))
    usage_drop = float(row.get("usage_drop_pct", 0.0))
    offer = str(row["recommended_offer"])

    # High-value guardrail: Human-in-the-Loop required
    high_value = (arpu >= 40.0) or (risk_rev >= 20.0) or (complaints >= 3)
    execution_mode = "Human-in-the-Loop" if high_value else "Auto-Send"

    # Channel and personalized retention copy
    if complaints >= 2:
        channel = "Priority Care Ticket + SMS"
        message = (
            f"We apologize for your recent experience. A senior specialist is reviewing "
            f"your account and applying a complimentary service credit (up to {max_discount_pct}% value)."
        )
    elif usage_drop <= -30:
        channel = "App Push + SMS"
        message = (
            f"Notice lighter data usage lately? Enjoy a bonus bundle tailored to your "
            f"{row['plan_type']} plan this month."
        )
    else:
        channel = "SMS"
        message = (
            f"Thank you for staying with us. Unlock a loyalty renewal offer "
            f"({offer}) on your next billing cycle."
        )

    # Estimated discount budget guardrail (capped at 15% of monthly ARPU)
    est_promo_cost_usd = round(min(arpu * 0.15, risk_rev * 0.5), 2)

    return {
        "execution_mode": execution_mode,
        "channel": channel,
        "est_promo_cost_usd": est_promo_cost_usd,
        "agent_status": "Pending Approval" if high_value else "Queued for Auto-Send",
        "personalized_message": message,
    }


def run_agent(
    input_csv: str = "cvm_priority_list.csv",
    output_csv: str = "agent_decisions.csv",
    max_discount_pct: int = 20,
) -> pd.DataFrame:
    """Run the CVM decision agent over the prioritized subscriber queue."""
    df = pd.read_csv(input_csv)
    decisions = df.apply(
        lambda r: decide_for_subscriber(r, max_discount_pct=max_discount_pct), axis=1
    )
    decisions_df = pd.DataFrame(list(decisions))

    out = pd.concat([df.reset_index(drop=True), decisions_df], axis=1)
    out.to_csv(output_csv, index=False)

    auto_cnt = (out["execution_mode"] == "Auto-Send").sum()
    hitl_cnt = (out["execution_mode"] == "Human-in-the-Loop").sum()
    print(
        f"Saved {output_csv} | Total: {len(out)} | "
        f"Auto-Send: {auto_cnt} | Human-in-the-Loop: {hitl_cnt}"
    )
    return out


if __name__ == "__main__":
    run_agent()