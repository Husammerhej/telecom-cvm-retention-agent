import json
import gradio as gr
import pandas as pd

from decision_agent import run_agent

DECISIONS_CSV = "agent_decisions.csv"


def load_summary() -> str:
    """Format model evaluation metrics and CVM concentration summary."""
    with open("metrics.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    return (
        f"LogReg ROC-AUC: {m['baseline_roc_auc']:.4f} | "
        f"XGB ROC-AUC: {m['xgb_roc_auc']:.4f} | "
        f"XGB PR-AUC: {m['xgb_pr_auc']:.4f} | "
        f"Top 20% Revenue at Risk: {m['top_20_pct_revenue_at_risk_share']:.2%}"
    )


def ensure_decisions_df() -> pd.DataFrame:
    """Load agent decisions file or generate it from the CVM priority queue."""
    try:
        return pd.read_csv(DECISIONS_CSV)
    except FileNotFoundError:
        return run_agent()


def filter_queue(plan_filter: str, offer_filter: str, top_n: int) -> pd.DataFrame:
    """Filter the prioritized CVM retention queue for commercial teams."""
    df = pd.read_csv("cvm_priority_list.csv")
    if plan_filter != "All":
        df = df[df["plan_type"] == plan_filter]
    if offer_filter != "All":
        df = df[df["recommended_offer"] == offer_filter]
    return df.head(int(top_n))


def filter_agent_queue(mode_filter: str, status_filter: str, top_n: int) -> pd.DataFrame:
    """Filter AI agent routing decisions and approval statuses."""
    df = ensure_decisions_df()
    if mode_filter != "All":
        df = df[df["execution_mode"] == mode_filter]
    if status_filter != "All":
        df = df[df["agent_status"] == status_filter]
    cols = [
        "customer_id",
        "plan_type",
        "arpu_usd",
        "revenue_at_risk_usd",
        "execution_mode",
        "channel",
        "est_promo_cost_usd",
        "agent_status",
        "personalized_message",
    ]
    available = [c for c in cols if c in df.columns]
    return df[available].head(int(top_n))


def run_agent_refresh(max_discount_pct: int, mode_filter: str, status_filter: str, top_n: int):
    """Re-run agent decisioning with updated discount guardrail."""
    run_agent(max_discount_pct=int(max_discount_pct))
    df = filter_agent_queue(mode_filter, status_filter, top_n)
    return df, f"Agent refreshed with max discount cap: {int(max_discount_pct)}%."


def review_decision(customer_id: str, action: str, mode_filter: str, status_filter: str, top_n: int):
    """Approve or reject a queued CVM decision and persist audit log."""
    df = ensure_decisions_df()
    mask = df["customer_id"] == customer_id
    if not mask.any():
        return filter_agent_queue(mode_filter, status_filter, top_n), f"Customer {customer_id} not found."

    new_status = "Approved & Sent" if action == "Approve" else "Rejected (Escalated)"
    df.loc[mask, "agent_status"] = new_status
    df.to_csv(DECISIONS_CSV, index=False)
    return filter_agent_queue(mode_filter, status_filter, top_n), f"{customer_id} -> {new_status}"


def build_app() -> gr.Blocks:
    """Build Gradio dashboard with CVM queue and Human-in-the-Loop agent controls."""
    queue_df = pd.read_csv("cvm_priority_list.csv")
    plans = ["All"] + sorted(queue_df["plan_type"].dropna().unique().tolist())
    offers = ["All"] + sorted(queue_df["recommended_offer"].dropna().unique().tolist())

    decisions_df = ensure_decisions_df()
    customer_ids = decisions_df["customer_id"].tolist()

    with gr.Blocks(title="Telecom CVM Autonomous Retention Agent") as demo:
        gr.Markdown("# Telecom Churn & CVM Autonomous Retention Agent")
        gr.Markdown(load_summary())

        with gr.Tab("CVM Priority Queue"):
            with gr.Row():
                plan_dd = gr.Dropdown(choices=plans, value="All", label="Plan Type")
                offer_dd = gr.Dropdown(choices=offers, value="All", label="Recommended Offer")
                top_n_slider = gr.Slider(
                    minimum=10, maximum=200, value=25, step=5, label="Rows to Display"
                )
            queue_table = gr.Dataframe(
                value=filter_queue("All", "All", 25), interactive=False
            )
            for ctrl in (plan_dd, offer_dd, top_n_slider):
                ctrl.change(
                    fn=filter_queue,
                    inputs=[plan_dd, offer_dd, top_n_slider],
                    outputs=queue_table,
                )

        with gr.Tab("AI Agent & HITL Approvals"):
            with gr.Row():
                mode_dd = gr.Dropdown(
                    choices=["All", "Human-in-the-Loop", "Auto-Send"],
                    value="Human-in-the-Loop",
                    label="Execution Mode",
                )
                status_dd = gr.Dropdown(
                    choices=[
                        "All",
                        "Pending Approval",
                        "Queued for Auto-Send",
                        "Approved & Sent",
                        "Rejected (Escalated)",
                    ],
                    value="All",
                    label="Agent Status",
                )
                agent_top_n = gr.Slider(
                    minimum=10, maximum=200, value=25, step=5, label="Rows to Display"
                )
                discount_cap = gr.Slider(
                    minimum=5, maximum=35, value=20, step=5, label="Max Offer Cap (%)"
                )
                refresh_btn = gr.Button("Run / Refresh Agent")

            status_msg = gr.Markdown("Ready.")
            agent_table = gr.Dataframe(
                value=filter_agent_queue("Human-in-the-Loop", "All", 25),
                interactive=False,
            )

            with gr.Row():
                cust_dd = gr.Dropdown(
                    choices=customer_ids,
                    value=customer_ids[0] if customer_ids else None,
                    label="Select Customer ID",
                )
                approve_btn = gr.Button("Approve", variant="primary")
                reject_btn = gr.Button("Reject")

            for ctrl in (mode_dd, status_dd, agent_top_n):
                ctrl.change(
                    fn=filter_agent_queue,
                    inputs=[mode_dd, status_dd, agent_top_n],
                    outputs=agent_table,
                )

            refresh_btn.click(
                fn=run_agent_refresh,
                inputs=[discount_cap, mode_dd, status_dd, agent_top_n],
                outputs=[agent_table, status_msg],
            )
            approve_btn.click(
                fn=lambda cid, m, s, n: review_decision(cid, "Approve", m, s, n),
                inputs=[cust_dd, mode_dd, status_dd, agent_top_n],
                outputs=[agent_table, status_msg],
            )
            reject_btn.click(
                fn=lambda cid, m, s, n: review_decision(cid, "Reject", m, s, n),
                inputs=[cust_dd, mode_dd, status_dd, agent_top_n],
                outputs=[agent_table, status_msg],
            )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()