from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_workflow_diagram():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        (0.03, 0.60, 0.18, 0.22, "Structured Dataset\nIBM Telco Churn"),
        (0.03, 0.18, 0.18, 0.22, "Supplementary Dataset\nLLM Call Outputs"),
        (0.28, 0.39, 0.18, 0.22, "Data Preparation\nCleaning + Encoding"),
        (0.52, 0.39, 0.18, 0.22, "Feature Engineering\nAggregation + Merge"),
        (0.76, 0.55, 0.18, 0.22, "Structured-Only\nExperiment"),
        (0.76, 0.21, 0.18, 0.22, "Hybrid\nExperiment"),
    ]

    colors = ["#d8ead3", "#fce5cd", "#d9e2f3", "#ead1dc", "#cfe2f3", "#d9ead3"]
    for (x, y, w, h, text), color in zip(boxes, colors):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1.5,
            edgecolor="#3d3d3d",
            facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12, weight="bold")

    arrowprops = dict(arrowstyle="->", linewidth=2, color="#555555")
    ax.annotate("", xy=(0.28, 0.50), xytext=(0.21, 0.71), arrowprops=arrowprops)
    ax.annotate("", xy=(0.28, 0.50), xytext=(0.21, 0.29), arrowprops=arrowprops)
    ax.annotate("", xy=(0.52, 0.50), xytext=(0.46, 0.50), arrowprops=arrowprops)
    ax.annotate("", xy=(0.76, 0.66), xytext=(0.70, 0.56), arrowprops=arrowprops)
    ax.annotate("", xy=(0.76, 0.32), xytext=(0.70, 0.44), arrowprops=arrowprops)

    ax.text(0.50, 0.88, "Proposed Hybrid Churn Prediction Workflow", ha="center", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_1_workflow.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison():
    metrics = pd.read_csv(ROOT / "outputs" / "model_metrics_by_experiment.csv")
    plot_df = metrics.copy()
    plot_df["label"] = plot_df["experiment"] + " | " + plot_df["model"]

    plt.figure(figsize=(14, 7))
    sns.barplot(data=plot_df, x="accuracy", y="label", hue="experiment", dodge=False, palette=["#6d9eeb", "#93c47d"])
    plt.title("Accuracy Comparison Across Structured-Only and Hybrid Experiments")
    plt.xlabel("Accuracy")
    plt.ylabel("Model and Experiment")
    plt.xlim(0.65, 1.0)
    plt.legend(title="Experiment", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_2_accuracy_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_signal_rates():
    telco = pd.read_excel(ROOT / "dataset" / "Telco_customer_churn.xlsx")
    llm = pd.read_csv(ROOT / "dataset" / "telco_llm_transcript_outputs.csv")

    llm["escalation_binary"] = (llm["escalation_flag"] == "Yes").astype(int)
    llm["unresolved_binary"] = llm["resolution_status"].isin(["Unresolved", "Escalated"]).astype(int)
    llm["high_signal_binary"] = llm["churn_signal_strength"].isin(["High", "Critical"]).astype(int)
    llm["critical_signal_binary"] = (llm["churn_signal_strength"] == "Critical").astype(int)

    merged = llm.merge(telco[["CustomerID", "Churn Label"]], left_on="customer_id", right_on="CustomerID", how="left")
    signal_df = (
        merged.groupby("Churn Label")[["escalation_binary", "unresolved_binary", "high_signal_binary", "critical_signal_binary"]]
        .mean()
        .reset_index()
        .melt(id_vars="Churn Label", var_name="signal", value_name="rate")
    )

    plt.figure(figsize=(12, 7))
    sns.barplot(data=signal_df, x="signal", y="rate", hue="Churn Label", palette=["#76a5af", "#e06666"])
    plt.title("Average Call-Signal Rates by Churn Outcome")
    plt.xlabel("Signal Variable")
    plt.ylabel("Average Rate")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_3_signal_rates.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_feature_importance():
    rf = pd.read_csv(ROOT / "outputs" / "random_forest_feature_importance_by_experiment.csv")
    hybrid = rf[rf["experiment"] == "Hybrid + Call Output"].head(12).copy()
    hybrid = hybrid.sort_values("importance", ascending=True)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=hybrid, x="importance", y="feature", color="#8e7cc3")
    plt.title("Top Hybrid Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_4_feature_importance.png", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    sns.set_theme(style="whitegrid")
    save_workflow_diagram()
    save_model_comparison()
    save_signal_rates()
    save_feature_importance()
    print(FIG_DIR)


if __name__ == "__main__":
    main()
