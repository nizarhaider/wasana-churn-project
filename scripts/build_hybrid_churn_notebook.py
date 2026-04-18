from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path("/Users/nizar/Documents/Projects/Churn Project")
NOTEBOOKS_DIR = ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


nb = nbf.v4.new_notebook()
nb["cells"] = [
    md(
        """
        # Hybrid Churn Modeling with Structured Telco Data and LLM Transcript Features

        This notebook builds a proposal-ready hybrid churn prediction workflow for:
        **Enhancing Customer Churn Prediction in Contact Center Operations through Hybrid Explainable AI and LLMs**

        The workflow:

        - loads the IBM Telco churn dataset and the synthetic transcript/LLM dataset
        - aggregates call-level transcript analytics into customer-level features
        - engineers structured, behavioral, and text features
        - trains a baseline model plus several `scikit-learn` pipeline models
        - compares evaluation metrics across models
        - visualizes class behavior and model explainability signals
        """
    ),
    code(
        """
        from pathlib import Path
        import warnings

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns

        from sklearn.base import clone
        from sklearn.compose import ColumnTransformer
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, SGDClassifier
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            accuracy_score,
            classification_report,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        warnings.filterwarnings("ignore")
        sns.set_theme(style="whitegrid", palette="Set2")
        plt.rcParams["figure.figsize"] = (10, 6)
        plt.rcParams["axes.titlesize"] = 14
        plt.rcParams["axes.labelsize"] = 11

        PROJECT_ROOT = Path.cwd().resolve()
        if not (PROJECT_ROOT / "dataset").exists():
            PROJECT_ROOT = PROJECT_ROOT.parent

        DATA_DIR = PROJECT_ROOT / "dataset"
        OUTPUT_DIR = PROJECT_ROOT / "outputs"
        OUTPUT_DIR.mkdir(exist_ok=True)

        RANDOM_STATE = 42
        """
    ),
    code(
        """
        telco = pd.read_excel(DATA_DIR / "Telco_customer_churn.xlsx")
        llm = pd.read_csv(DATA_DIR / "telco_llm_transcript_outputs.csv", parse_dates=["interaction_date"])

        print("Structured telco shape:", telco.shape)
        print("LLM transcript shape:", llm.shape)

        display(telco.head(3))
        display(llm.head(3))
        """
    ),
    md(
        """
        ## Aggregate Transcript Signals to the Customer Level

        The transcript file is interaction-level. To model churn at the customer level, we aggregate:

        - call volume and recency
        - average and worst sentiment
        - escalation and unresolved-call behavior
        - intent frequency patterns
        - churn-signal intensity patterns
        - concatenated transcript and LLM summary text
        """
    ),
    code(
        """
        def most_common_or_unknown(series: pd.Series) -> str:
            mode = series.mode(dropna=True)
            return mode.iloc[0] if not mode.empty else "Unknown"

        llm = llm.copy()
        llm["escalation_binary"] = (llm["escalation_flag"] == "Yes").astype(int)
        llm["unresolved_binary"] = llm["resolution_status"].isin(["Unresolved", "Escalated"]).astype(int)
        llm["resolved_binary"] = (llm["resolution_status"] == "Resolved").astype(int)
        llm["negative_sentiment_binary"] = llm["sentiment_label"].isin(["Negative", "Very Negative"]).astype(int)
        llm["high_signal_binary"] = llm["churn_signal_strength"].isin(["High", "Critical"]).astype(int)
        llm["critical_signal_binary"] = (llm["churn_signal_strength"] == "Critical").astype(int)

        primary_intent_counts = pd.get_dummies(llm["primary_intent"], prefix="intent").groupby(llm["customer_id"]).sum()
        resolution_counts = pd.get_dummies(llm["resolution_status"], prefix="resolution").groupby(llm["customer_id"]).sum()
        signal_counts = pd.get_dummies(llm["churn_signal_strength"], prefix="signal").groupby(llm["customer_id"]).sum()

        customer_llm = (
            llm.groupby("customer_id")
            .agg(
                interaction_count=("interaction_id", "count"),
                avg_sentiment_score=("sentiment_score", "mean"),
                min_sentiment_score=("sentiment_score", "min"),
                max_sentiment_score=("sentiment_score", "max"),
                std_sentiment_score=("sentiment_score", "std"),
                escalation_rate=("escalation_binary", "mean"),
                unresolved_rate=("unresolved_binary", "mean"),
                resolved_rate=("resolved_binary", "mean"),
                negative_sentiment_rate=("negative_sentiment_binary", "mean"),
                high_signal_rate=("high_signal_binary", "mean"),
                critical_signal_rate=("critical_signal_binary", "mean"),
                unique_primary_intents=("primary_intent", "nunique"),
                unique_secondary_intents=("secondary_intent", "nunique"),
                max_call_sequence=("call_sequence_6m", "max"),
                latest_interaction_date=("interaction_date", "max"),
                dominant_primary_intent=("primary_intent", most_common_or_unknown),
                dominant_secondary_intent=("secondary_intent", most_common_or_unknown),
                dominant_resolution=("resolution_status", most_common_or_unknown),
                dominant_signal=("churn_signal_strength", most_common_or_unknown),
                transcript_corpus=("transcript", lambda s: " ".join(s.astype(str))),
                summary_corpus=("llm_summary", lambda s: " ".join(s.astype(str))),
            )
            .join(primary_intent_counts, how="left")
            .join(resolution_counts, how="left")
            .join(signal_counts, how="left")
            .reset_index()
        )

        customer_llm["std_sentiment_score"] = customer_llm["std_sentiment_score"].fillna(0)
        reference_date = llm["interaction_date"].max() + pd.Timedelta(days=1)
        customer_llm["days_since_last_interaction"] = (
            reference_date - customer_llm["latest_interaction_date"]
        ).dt.days

        rate_columns = [
            col
            for col in customer_llm.columns
            if col.startswith("intent_") or col.startswith("resolution_") or col.startswith("signal_")
        ]
        for col in rate_columns:
            customer_llm[f"{col}_rate"] = customer_llm[col] / customer_llm["interaction_count"]

        customer_llm.head()
        """
    ),
    md(
        """
        ## Merge Structured and Transcript Features

        A few IBM columns are intentionally excluded from training because they directly leak the target
        or are not useful for modeling in this proposal notebook.
        """
    ),
    code(
        """
        telco = telco.copy()
        telco["Total Charges"] = pd.to_numeric(telco["Total Charges"], errors="coerce")

        hybrid = telco.merge(customer_llm, left_on="CustomerID", right_on="customer_id", how="left")

        hybrid["churn_target"] = (hybrid["Churn Label"] == "Yes").astype(int)

        leakage_or_unused = [
            "CustomerID",
            "customer_id",
            "Count",
            "Country",
            "State",
            "Lat Long",
            "Latitude",
            "Longitude",
            "Churn Label",
            "Churn Value",
            "Churn Score",
            "Churn Reason",
            "latest_interaction_date",
        ]
        hybrid = hybrid.drop(columns=leakage_or_unused)

        low_variance_cols = [col for col in hybrid.columns if col != "churn_target" and hybrid[col].nunique(dropna=False) <= 1]
        hybrid = hybrid.drop(columns=low_variance_cols)

        hybrid["transcript_corpus"] = hybrid["transcript_corpus"].fillna("")
        hybrid["summary_corpus"] = hybrid["summary_corpus"].fillna("")

        numeric_cols = hybrid.select_dtypes(include=["number", "bool"]).columns.tolist()
        numeric_features = [col for col in numeric_cols if col != "churn_target"]
        text_features = ["transcript_corpus", "summary_corpus"]
        categorical_features = [
            col for col in hybrid.columns if col not in numeric_features + text_features + ["churn_target"]
        ]

        print("Hybrid modeling frame:", hybrid.shape)
        print("Numeric features:", len(numeric_features))
        print("Categorical features:", len(categorical_features))
        print("Text features:", text_features)

        hybrid.head()
        """
    ),
    md(
        """
        ## Exploratory Visualizations

        These charts help show why the hybrid setup is meaningful before training models.
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 3, figsize=(20, 5))

        sns.countplot(data=telco, x="Churn Label", hue="Churn Label", palette=["#4C956C", "#D1495B"], ax=axes[0], legend=False)
        axes[0].set_title("Churn Class Distribution")
        axes[0].set_xlabel("Churn Label")
        axes[0].set_ylabel("Customers")

        llm_with_target = llm.merge(telco[["CustomerID", "Churn Label"]], left_on="customer_id", right_on="CustomerID", how="left")
        intent_order = llm_with_target["primary_intent"].value_counts().index
        sns.countplot(
            data=llm_with_target,
            y="primary_intent",
            hue="Churn Label",
            order=intent_order,
            palette=["#4C956C", "#D1495B"],
            ax=axes[1],
        )
        axes[1].set_title("Primary Intent Distribution by Churn")
        axes[1].set_xlabel("Interactions")
        axes[1].set_ylabel("Primary Intent")

        sns.boxplot(
            data=llm_with_target,
            x="Churn Label",
            y="sentiment_score",
            hue="Churn Label",
            palette=["#4C956C", "#D1495B"],
            ax=axes[2],
            legend=False,
        )
        axes[2].set_title("Sentiment Score by Churn")
        axes[2].set_xlabel("Churn Label")
        axes[2].set_ylabel("Sentiment Score")

        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        """
        ## Train/Test Split and `scikit-learn` Pipelines

        We use:

        - `DummyClassifier` as the baseline
        - `LogisticRegression` as a strong interpretable hybrid model
        - `SGDClassifier` as a sparse-friendly linear alternative
        - `RandomForestClassifier` for non-linear structured behavior
        - `HistGradientBoostingClassifier` as a second tree-based benchmark
        """
    ),
    code(
        """
        X = hybrid.drop(columns="churn_target")
        y = hybrid["churn_target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=RANDOM_STATE,
        )

        full_preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
                ("text_transcript", TfidfVectorizer(max_features=350, ngram_range=(1, 2), stop_words="english"), "transcript_corpus"),
                ("text_summary", TfidfVectorizer(max_features=150, ngram_range=(1, 2), stop_words="english"), "summary_corpus"),
            ],
            remainder="drop",
        )

        structured_preprocessor = ColumnTransformer(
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
            remainder="drop",
        )

        models = {
            "Baseline Dummy": Pipeline(
                steps=[("model", DummyClassifier(strategy="most_frequent"))]
            ),
            "Logistic Regression": Pipeline(
                steps=[
                    ("preprocessor", full_preprocessor),
                    ("model", LogisticRegression(max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
            "SGD Classifier": Pipeline(
                steps=[
                    ("preprocessor", full_preprocessor),
                    (
                        "model",
                        SGDClassifier(
                            loss="log_loss",
                            penalty="elasticnet",
                            alpha=1e-4,
                            max_iter=2500,
                            early_stopping=True,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "Random Forest": Pipeline(
                steps=[
                    ("preprocessor", structured_preprocessor),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=350,
                            min_samples_leaf=2,
                            class_weight="balanced_subsample",
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "HistGradientBoosting": Pipeline(
                steps=[
                    ("preprocessor", structured_preprocessor),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_depth=6,
                            max_iter=300,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        }

        def extract_scores(fitted_pipeline, features):
            if hasattr(fitted_pipeline, "predict_proba"):
                return fitted_pipeline.predict_proba(features)[:, 1]
            if hasattr(fitted_pipeline, "decision_function"):
                return fitted_pipeline.decision_function(features)
            return fitted_pipeline.predict(features)

        fitted_models = {}
        evaluation_rows = []
        score_registry = {}

        for model_name, pipeline in models.items():
            estimator = clone(pipeline)
            estimator.fit(X_train, y_train)
            preds = estimator.predict(X_test)
            scores = extract_scores(estimator, X_test)

            evaluation_rows.append(
                {
                    "model": model_name,
                    "accuracy": accuracy_score(y_test, preds),
                    "precision": precision_score(y_test, preds, zero_division=0),
                    "recall": recall_score(y_test, preds, zero_division=0),
                    "f1_score": f1_score(y_test, preds, zero_division=0),
                    "roc_auc": roc_auc_score(y_test, scores),
                }
            )

            fitted_models[model_name] = estimator
            score_registry[model_name] = scores

        metrics_df = pd.DataFrame(evaluation_rows).sort_values("f1_score", ascending=False).reset_index(drop=True)
        metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
        display(metrics_df.style.format({"accuracy": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}", "f1_score": "{:.3f}", "roc_auc": "{:.3f}"}))
        """
    ),
    code(
        """
        metric_plot_df = metrics_df.melt(
            id_vars="model",
            value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
            var_name="metric",
            value_name="value",
        )

        fig, axes = plt.subplots(1, 2, figsize=(18, 6))

        sns.barplot(data=metric_plot_df, x="metric", y="value", hue="model", ax=axes[0])
        axes[0].set_title("Model Metrics Comparison")
        axes[0].set_ylim(0, 1.05)
        axes[0].tick_params(axis="x", rotation=15)

        for model_name, scores in score_registry.items():
            fpr, tpr, _ = roc_curve(y_test, scores)
            axes[1].plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={roc_auc_score(y_test, scores):.3f})")
        axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[1].set_title("ROC Curves by Model")
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].legend(loc="lower right")

        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        """
        ## Best Model Inspection

        We inspect the best-performing model using F1 score and then visualize:

        - confusion matrix
        - top positive and negative logistic coefficients
        - top random forest feature importances
        """
    ),
    code(
        """
        best_model_name = metrics_df.iloc[0]["model"]
        best_model = fitted_models[best_model_name]
        best_predictions = best_model.predict(X_test)

        print("Best model:", best_model_name)
        print()
        print(classification_report(y_test, best_predictions, target_names=["No Churn", "Churn"]))

        ConfusionMatrixDisplay.from_predictions(y_test, best_predictions, display_labels=["No Churn", "Churn"], cmap="Blues")
        plt.title(f"Confusion Matrix - {best_model_name}")
        plt.show()
        """
    ),
    code(
        """
        logistic_model = fitted_models["Logistic Regression"]
        logistic_feature_names = logistic_model.named_steps["preprocessor"].get_feature_names_out()
        logistic_coefs = logistic_model.named_steps["model"].coef_[0]

        coef_df = (
            pd.DataFrame({"feature": logistic_feature_names, "coefficient": logistic_coefs})
            .assign(abs_coefficient=lambda df: df["coefficient"].abs())
            .sort_values("abs_coefficient", ascending=False)
        )
        coef_df.to_csv(OUTPUT_DIR / "logistic_feature_weights.csv", index=False)

        top_positive = coef_df.sort_values("coefficient", ascending=False).head(15)
        top_negative = coef_df.sort_values("coefficient", ascending=True).head(15)

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        sns.barplot(data=top_positive, y="feature", x="coefficient", color="#D1495B", ax=axes[0])
        axes[0].set_title("Top Positive Logistic Features for Churn")
        axes[0].set_xlabel("Coefficient")
        axes[0].set_ylabel("")

        sns.barplot(data=top_negative, y="feature", x="coefficient", color="#4C956C", ax=axes[1])
        axes[1].set_title("Top Negative Logistic Features for Churn")
        axes[1].set_xlabel("Coefficient")
        axes[1].set_ylabel("")

        plt.tight_layout()
        plt.show()
        """
    ),
    code(
        """
        rf_model = fitted_models["Random Forest"]
        rf_feature_names = rf_model.named_steps["preprocessor"].get_feature_names_out()
        rf_importances = rf_model.named_steps["model"].feature_importances_

        rf_importance_df = (
            pd.DataFrame({"feature": rf_feature_names, "importance": rf_importances})
            .sort_values("importance", ascending=False)
        )
        rf_importance_df.to_csv(OUTPUT_DIR / "random_forest_feature_importance.csv", index=False)

        top_rf = rf_importance_df.head(20)

        plt.figure(figsize=(10, 8))
        sns.barplot(data=top_rf, y="feature", x="importance", color="#577590")
        plt.title("Top Random Forest Feature Importances")
        plt.xlabel("Importance")
        plt.ylabel("")
        plt.tight_layout()
        plt.show()
        """
    ),
    code(
        """
        hybrid.to_csv(OUTPUT_DIR / "hybrid_customer_modeling_frame.csv", index=False)

        print("Saved outputs:")
        print("-", OUTPUT_DIR / "model_metrics.csv")
        print("-", OUTPUT_DIR / "logistic_feature_weights.csv")
        print("-", OUTPUT_DIR / "random_forest_feature_importance.csv")
        print("-", OUTPUT_DIR / "hybrid_customer_modeling_frame.csv")
        """
    ),
]

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.14",
    },
}

(NOTEBOOKS_DIR / "hybrid_churn_modeling.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print(NOTEBOOKS_DIR / "hybrid_churn_modeling.ipynb")
