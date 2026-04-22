import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib.patches import FancyBboxPatch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
STRUCTURED_EXPERIMENT = "Structured Only (No Call Output)"
HYBRID_EXPERIMENT = "Hybrid + Call Output"
STRUCTURED_FRAME = OUTPUT_DIR / "structured_customer_modeling_frame.csv"
HYBRID_FRAME = OUTPUT_DIR / "hybrid_customer_modeling_frame.csv"
SHAP_OUTPUT = OUTPUT_DIR / "shap_feature_importance_by_experiment.csv"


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
    metrics = pd.read_csv(OUTPUT_DIR / "model_metrics_by_experiment.csv")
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
    rf = pd.read_csv(OUTPUT_DIR / "random_forest_feature_importance_by_experiment.csv")
    hybrid = rf[rf["experiment"] == HYBRID_EXPERIMENT].head(12).copy()
    hybrid = hybrid.sort_values("importance", ascending=True)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=hybrid, x="importance", y="feature", color="#8e7cc3")
    plt.title("Top Hybrid Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_4_feature_importance.png", dpi=220, bbox_inches="tight")
    plt.close()


def load_modeling_frame(experiment):
    if experiment == STRUCTURED_EXPERIMENT:
        frame = pd.read_csv(STRUCTURED_FRAME)
    else:
        frame = pd.read_csv(HYBRID_FRAME).drop(columns=["transcript_corpus", "summary_corpus"], errors="ignore")

    features = frame.drop(columns=["churn_target"])
    target = frame["churn_target"]

    numeric_features = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in features.columns if column not in numeric_features]
    return features, target, numeric_features, categorical_features


def prettify_feature_name(feature_name, categorical_features):
    raw_name = feature_name.split("__", 1)[-1]
    for categorical in categorical_features:
        prefix = f"{categorical}_"
        if raw_name == categorical or raw_name.startswith(prefix):
            return categorical
    return raw_name


def feature_family(feature_group, structured_columns):
    return "Structured Feature" if feature_group in structured_columns else "Call Output Feature"


def build_shap_importance(experiment):
    structured_columns = set(pd.read_csv(STRUCTURED_FRAME).drop(columns=["churn_target"]).columns)
    features, target, numeric_features, categorical_features = load_modeling_frame(experiment)

    X_train, X_test, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ],
    )

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_encoded, y_train)

    sample_size = min(400, len(X_test_encoded))
    sample = X_test_encoded[:sample_size]
    shap_values = shap.TreeExplainer(model).shap_values(sample)
    feature_names = preprocessor.get_feature_names_out()

    importance = pd.DataFrame(
        {
            "experiment": experiment,
            "encoded_feature": feature_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    )
    importance["feature_group"] = importance["encoded_feature"].map(
        lambda name: prettify_feature_name(name, categorical_features)
    )
    importance["feature_family"] = importance["feature_group"].map(
        lambda name: feature_family(name, structured_columns)
    )

    grouped = (
        importance.groupby(["experiment", "feature_group", "feature_family"], as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def save_shap_figures():
    structured_shap = build_shap_importance(STRUCTURED_EXPERIMENT)
    hybrid_shap = build_shap_importance(HYBRID_EXPERIMENT)
    shap_df = pd.concat([structured_shap, hybrid_shap], ignore_index=True)
    shap_df.to_csv(SHAP_OUTPUT, index=False)

    structured_top = structured_shap.head(12).sort_values("mean_abs_shap", ascending=True)
    plt.figure(figsize=(11, 7))
    sns.barplot(data=structured_top, x="mean_abs_shap", y="feature_group", color="#5b8ff9")
    plt.title("Structured-Only SHAP Drivers")
    plt.xlabel("Mean |SHAP value|")
    plt.ylabel("Feature Group")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_5_structured_shap.png", dpi=220, bbox_inches="tight")
    plt.close()

    hybrid_top = hybrid_shap.head(12).sort_values("mean_abs_shap", ascending=True)
    plt.figure(figsize=(11, 7))
    sns.barplot(
        data=hybrid_top,
        x="mean_abs_shap",
        y="feature_group",
        hue="feature_family",
        dodge=False,
        palette={"Structured Feature": "#6d9eeb", "Call Output Feature": "#e69138"},
    )
    plt.title("Hybrid SHAP Drivers")
    plt.xlabel("Mean |SHAP value|")
    plt.ylabel("Feature Group")
    plt.legend(title="Feature Family", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_6_hybrid_shap.png", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    sns.set_theme(style="whitegrid")
    save_workflow_diagram()
    save_model_comparison()
    save_signal_rates()
    save_feature_importance()
    save_shap_figures()
    print(FIG_DIR)


if __name__ == "__main__":
    main()
