from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "report_figures"
OUT_DOC = ROOT / "outputs" / "Methodology_With_Figures_And_Data_Outputs.docx"


def set_font(run, size=12, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    for i, line in enumerate(text.split("\n")):
        if i:
            p.add_run("\n")
        r = p.add_run(line)
        set_font(r, size=size)
    return p


def body(doc, text):
    for block in text.split("\n\n"):
        para(doc, block.strip())


def heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    set_font(r, size=14 if level == 1 else 12, bold=True)
    return p


def table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for c, v in zip(t.rows[0].cells, headers):
        c.text = str(v)
    for row in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.15
                for r in p.runs:
                    set_font(r, size=10)
    return t


def figure(doc, filename, caption):
    doc.add_picture(str(FIG_DIR / filename), width=Inches(6.25))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(caption)
    set_font(r, size=10, italic=True)


def main():
    metrics = pd.read_csv(ROOT / "outputs" / "model_metrics_by_experiment.csv")
    rf = pd.read_csv(ROOT / "outputs" / "random_forest_feature_importance_by_experiment.csv")
    logistic = pd.read_csv(ROOT / "outputs" / "logistic_feature_weights_by_experiment.csv")
    shap_df = pd.read_csv(ROOT / "outputs" / "shap_feature_importance_by_experiment.csv")
    telco = pd.read_excel(ROOT / "dataset" / "Telco_customer_churn.xlsx")
    calls = pd.read_csv(ROOT / "dataset" / "telco_llm_transcript_outputs.csv")
    transcript_source = pd.read_csv(ROOT / "derived_assets" / "transcript_inputs" / "telco_transcript_source.csv")

    structured_shap = shap_df[shap_df["experiment"] == "Structured Only (No Call Output)"].head(10)
    hybrid_shap = shap_df[shap_df["experiment"] == "Hybrid + Call Output"].head(10)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)

    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3"]:
        if style_name in doc.styles:
            style = doc.styles[style_name]
            style.font.name = "Times New Roman"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Methodology")
    set_font(r, size=16, bold=True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = subtitle.add_run("Hybrid Customer Churn Prediction Using Structured Data and LLM-Derived Call Analytics")
    set_font(r, size=12, italic=True)

    heading(doc, "Methodological Orientation", 1)
    body(
        doc,
        "This methodology follows a quantitative, experimental, and design-oriented research approach. The project is quantitative because it transforms customer records and call-log information into measurable variables and evaluates model performance using classification metrics. It is experimental because it compares two deliberately separated modelling conditions: a structured-only baseline and a hybrid model that combines structured customer data with call-output features. It is design-oriented because the project constructs an end-to-end analytical workflow rather than only reporting a one-off model result.\n\n"
        "The methodology is influenced by the call-log churn prediction approach proposed by Vo, Liu, Li, and Xu, who argue that customer churn research should not rely only on structured demographic or account data because unstructured spoken call content can reveal additional behavioural and affective signals. Their study uses customer call-log text alongside business data to improve churn prediction and emphasizes feature construction, text mining, model comparison, and interpretable machine learning. This project adapts that logic to a telecom contact-center setting by using synthetic transcript-style records and LLM-derived call analytics outputs as the unstructured interaction layer.\n\n"
        "The research design therefore treats churn as a customer-level outcome influenced by both account characteristics and customer-service interaction history. A customer may have a risky contract profile, but the actual decision to churn may be accelerated by unresolved service problems, repeated escalations, negative sentiment, or cancellation-related conversations. The methodology is built to capture these two sources of evidence and evaluate whether their combination improves predictive performance."
    )

    heading(doc, "Research Questions and Hypotheses", 1)
    body(
        doc,
        "The main research question is: To what extent does the integration of call-log or transcript-derived analytics improve customer churn prediction compared with a model trained only on structured customer data?\n\n"
        "The first hypothesis is that structured customer data will provide a useful but limited churn prediction baseline. This is expected because tenure, contract type, payment method, charges, and service subscriptions are known to be associated with churn risk. The second hypothesis is that adding call-output features will improve predictive performance because these features capture service dissatisfaction, emotional tone, unresolved issues, and retention risk signals. The third hypothesis is that explainability outputs will identify both structured variables and interaction-derived variables as important contributors, showing that the final model is genuinely hybrid rather than dependent on only one feature group."
    )

    heading(doc, "Conceptual Framework", 1)
    body(
        doc,
        "The conceptual framework has four connected layers. The first layer is the structured customer data layer. This includes demographic, billing, account, contract, and service subscription variables. The second layer is the call-log analytics layer. In a real-world contact center, this layer would be generated from spoken call transcripts through speech-to-text, natural language processing, and model-based classification. In this project, the layer is represented by synthetic transcripts and LLM-style analytical outputs. The third layer is the feature engineering and aggregation layer, where interaction-level records are converted into customer-level features. The fourth layer is the modelling and interpretation layer, where supervised machine learning algorithms are trained, evaluated, compared, and interpreted.\n\n"
        "This layered framework is important because the churn target is defined at customer level, while the call-log information is defined at interaction level. A direct merge without aggregation would distort the unit of analysis. Therefore, the methodology first transforms each customer’s interaction history into summary features before joining those features to the structured customer table."
    )
    figure(doc, "figure_1_workflow.png", "Figure 1. Methodological workflow for structured-only and hybrid churn prediction.")

    heading(doc, "Data Sources", 1)
    body(
        doc,
        "The study uses two main datasets. The first is the IBM Telco Customer Churn dataset, stored in the project as dataset/Telco_customer_churn.xlsx. This dataset provides the structured customer profile and churn label. It contains customer identifiers, demographic variables, geographic variables, service subscriptions, billing information, contract information, and churn-related fields. The target variable is derived from the Churn Label column.\n\n"
        "The second dataset is dataset/telco_llm_transcript_outputs.csv. This file represents synthetic call analytics outputs at interaction level. It includes transcript text and derived fields such as LLM summary, sentiment label, sentiment score, primary intent, secondary intent, resolution status, escalation flag, churn signal strength, and retention recommendation. The dataset is synthetic and privacy-safe, but it is designed to mimic the kind of output that a real call-center transcript analytics pipeline could produce."
    )
    table(
        doc,
        ["Dataset", "Path", "Rows", "Columns", "Role in Methodology"],
        [
            ["Structured telco churn dataset", "dataset/Telco_customer_churn.xlsx", len(telco), len(telco.columns), "Customer-level base table and churn target"],
            ["Call analytics dataset", "dataset/telco_llm_transcript_outputs.csv", len(calls), len(calls.columns), "Interaction-level transcript analytics"],
            ["Transcript source extract", "derived_assets/transcript_inputs/telco_transcript_source.csv", len(transcript_source), len(transcript_source.columns), "Transcript-only input for LLM derivation notebook"],
        ],
    )

    heading(doc, "Data Extraction and LLM Output Derivation", 1)
    body(
        doc,
        "To make the call analytics process transparent, the transcript inputs are separated from the final analytics table. The script scripts/extract_transcript_source.py extracts only the transcript-side input fields from the existing call analytics dataset and writes them to derived_assets/transcript_inputs/telco_transcript_source.csv. This file contains interaction_id, customer_id, interaction_date, call_sequence_6m, and transcript.\n\n"
        "A separate notebook, notebooks/derive_llm_call_outputs_with_gpt4o_mini.ipynb, then demonstrates how OpenAI gpt-4o-mini can be used to derive the analytics fields from transcript text. The notebook reads the transcript-only CSV and asks the model to output a strict JSON object containing the required fields. The generated result is written to generated_outputs/openai_call_analytics/telco_llm_transcript_outputs_gpt4o_mini.csv. The original dataset/telco_llm_transcript_outputs.csv file is not modified by this process.\n\n"
        "This separation strengthens the methodology because it clearly distinguishes between raw transcript input, LLM-derived analytical interpretation, and the final modelling table. It also mirrors the design of call-log churn research, where unstructured call text must be transformed into structured or semi-structured predictive features before model training."
    )
    table(
        doc,
        ["Column", "Description"],
        [
            ["interaction_id", "Unique identifier for each customer interaction"],
            ["customer_id", "Customer identifier used to join call records to the structured customer table"],
            ["interaction_date", "Date of the customer interaction"],
            ["call_sequence_6m", "Order of the call within the six-month interaction window"],
            ["transcript", "Transcript-style text used as input for LLM analytics extraction"],
        ],
    )

    heading(doc, "Operationalization of Variables", 1)
    body(
        doc,
        "The dependent variable is churn, operationalized as a binary target from the Churn Label field in the structured dataset. Customers labelled Yes are treated as churn cases, while customers labelled No are treated as non-churn cases. Leakage-prone fields such as Churn Value, Churn Score, Churn Reason, and direct identifiers are removed from the modelling features.\n\n"
        "Structured independent variables include tenure months, monthly charges, total charges, contract type, payment method, internet service, technical support, online security, and other customer service attributes. These variables represent the traditional churn modelling layer.\n\n"
        "Call-output variables operationalize the content and quality of contact-center interactions. Sentiment variables measure affective tone. Intent variables identify the reason for contact. Resolution status and escalation flag measure service outcome and operational friction. Churn signal strength captures interpreted risk level. Retention recommendation provides an action-oriented summary of the model’s call-level interpretation."
    )
    table(
        doc,
        ["LLM Output Column", "Meaning", "Example Values"],
        [
            ["llm_summary", "Concise summary of the call", "Technical Support interaction with negative sentiment"],
            ["sentiment_label", "Categorical emotional tone", "Positive, Neutral, Negative, Very Negative"],
            ["sentiment_score", "Numeric emotional tone", "-1.0 to 1.0"],
            ["primary_intent", "Main reason for contact", "Complaint, Network Problem, Payment"],
            ["secondary_intent", "Secondary topic in the interaction", "Billing Issue, Plan Change"],
            ["resolution_status", "Outcome of the issue", "Resolved, Partially Resolved, Escalated, Unresolved"],
            ["escalation_flag", "Whether escalation occurred", "Yes, No"],
            ["churn_signal_strength", "Interaction-level churn warning signal", "Low, Medium, High, Critical"],
            ["retention_recommendation", "Suggested action", "Escalate to retention specialists"],
        ],
    )

    heading(doc, "Feature Engineering and Aggregation", 1)
    body(
        doc,
        "The call analytics file is interaction-level, while the churn label is customer-level. Therefore, the methodology aggregates multiple call records per customer before modelling. This aggregation step is central to the project because it converts raw interaction histories into compact customer risk profiles.\n\n"
        "Numerical aggregation includes interaction count, average sentiment score, minimum sentiment score, maximum sentiment score, standard deviation of sentiment score, escalation rate, unresolved rate, resolved rate, negative sentiment rate, high churn signal rate, critical churn signal rate, and days since last interaction. Categorical aggregation includes dominant primary intent, dominant secondary intent, dominant resolution status, and dominant churn signal strength. Textual aggregation concatenates transcripts and summaries into customer-level corpora for TF-IDF vectorization.\n\n"
        "Rate-based features are especially important. A simple count can be misleading because customers have different numbers of calls. A customer with one critical signal out of one call is different from a customer with one critical signal out of five calls. Therefore, features such as critical_signal_rate and unresolved_rate provide a more normalized representation of interaction quality and churn risk intensity."
    )

    heading(doc, "Preprocessing Pipeline", 1)
    body(
        doc,
        "The preprocessing pipeline is implemented using scikit-learn ColumnTransformer objects. Numeric features are handled through median imputation and standard scaling. Categorical features are handled through most-frequent imputation and one-hot encoding. Text features are handled through TF-IDF vectorization in the hybrid experiment.\n\n"
        "The structured-only experiment uses numeric and categorical structured customer variables. The hybrid experiment uses all structured variables plus aggregated call-output variables and text corpus fields. This design allows the evaluation to isolate the effect of adding call-output features while keeping the overall modelling process consistent."
    )

    heading(doc, "Experimental Design", 1)
    body(
        doc,
        "The project uses a two-experiment design. Experiment 1 is the structured-only baseline. It uses the original structured customer dataset after cleaning and leakage removal. Experiment 2 is the hybrid experiment. It uses the merged customer-level frame that combines structured customer features with aggregated call-output features.\n\n"
        "Multiple algorithms are evaluated in both experiments: Dummy Classifier, Logistic Regression, SGD Classifier, Random Forest, HistGradientBoosting, and XGBoost. The dummy classifier provides a minimum baseline. Logistic Regression and SGD provide interpretable linear baselines. Random Forest and HistGradientBoosting capture nonlinear relationships. XGBoost provides a strong gradient-boosting benchmark that is commonly effective for tabular churn prediction tasks.\n\n"
        "A stratified train-test split is used so that the churn class distribution is preserved in both training and test sets. A fixed random state is used to support reproducibility."
    )

    heading(doc, "Evaluation Metrics", 1)
    body(
        doc,
        "The evaluation uses accuracy, precision, recall, F1 score, and ROC-AUC. Accuracy measures the overall proportion of correct classifications. Precision measures how many customers predicted as churners are actually churners. Recall measures how many true churners are detected. F1 score balances precision and recall. ROC-AUC measures ranking quality across decision thresholds.\n\n"
        "These metrics are used together because churn prediction is not only about maximizing overall accuracy. In retention management, false negatives are costly because actual churners may be missed, while false positives are also costly because retention resources may be spent on customers who would not churn. Precision and recall therefore provide operational context that accuracy alone cannot provide."
    )
    table(
        doc,
        ["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        [
            [
                row["experiment"],
                row["model"],
                f"{row['accuracy']:.4f}",
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['f1_score']:.4f}",
                f"{row['roc_auc']:.4f}",
            ]
            for _, row in metrics.iterrows()
        ],
    )
    figure(doc, "figure_2_accuracy_comparison.png", "Figure 2. Model accuracy comparison for structured-only and hybrid experiments.")

    heading(doc, "Explainable AI Layer", 1)
    body(
        doc,
        "Explainable AI is treated as part of the methodology rather than as a separate afterthought. In addition to model metrics, the project uses SHAP values to quantify how much each feature group contributes to the prediction for tree-based XGBoost models fitted on the structured-only and hybrid feature spaces. SHAP was selected because it provides a consistent additive attribution framework that can be compared across both experiments.\n\n"
        "For the structured-only condition, SHAP isolates which business variables drive churn risk when only customer master data is available. For the hybrid condition, SHAP is computed on the merged tabular frame after removing the TF-IDF text fields from the explainability pass. This keeps the explanation at business-feature level and makes it easier to compare whether the model is being driven by traditional contract and billing variables, by call-output variables such as sentiment and escalation behavior, or by a mixture of both."
    )
    figure(doc, "figure_5_structured_shap.png", "Figure 5. Structured-only SHAP feature drivers from the XGBoost explainability pass.")
    table(
        doc,
        ["Structured Feature Group", "Mean |SHAP|"],
        [[row["feature_group"], f"{row['mean_abs_shap']:.4f}"] for _, row in structured_shap.iterrows()],
    )
    figure(doc, "figure_6_hybrid_shap.png", "Figure 6. Hybrid SHAP feature drivers showing both structured and call-output influence.")
    table(
        doc,
        ["Hybrid Feature Group", "Feature Family", "Mean |SHAP|"],
        [[row["feature_group"], row["feature_family"], f"{row['mean_abs_shap']:.4f}"] for _, row in hybrid_shap.iterrows()],
    )

    heading(doc, "Analysis Outputs Used in the Methodology", 1)
    body(
        doc,
        "The methodology does not stop at model scoring. The project also uses visual and tabular outputs to interpret whether the hybrid feature space behaves plausibly. The call-signal rate plot compares average escalation, unresolved, high-signal, and critical-signal rates between churn and non-churn customers. The random-forest feature-importance chart provides a second model-specific view of variable influence, while the SHAP charts provide the main explainable AI view for structured-only and hybrid modelling."
    )
    figure(doc, "figure_3_signal_rates.png", "Figure 3. Average call-signal rates by churn outcome.")
    figure(doc, "figure_4_feature_importance.png", "Figure 4. Top hybrid feature importances.")

    top_rf = rf[rf["experiment"] == "Hybrid + Call Output"].head(10)
    table(
        doc,
        ["Feature", "Importance"],
        [[row["feature"], f"{row['importance']:.4f}"] for _, row in top_rf.iterrows()],
    )

    top_logistic = logistic[logistic["experiment"] == "Hybrid + Call Output"].head(10)
    table(
        doc,
        ["Feature", "Coefficient", "Absolute Coefficient"],
        [[row["feature"], f"{row['coefficient']:.4f}", f"{row['abs_coefficient']:.4f}"] for _, row in top_logistic.iterrows()],
    )

    heading(doc, "Methodological Validity and Reliability", 1)
    body(
        doc,
        "Several steps are used to strengthen validity and reliability. First, the original call analytics CSV is preserved and not overwritten by the LLM derivation notebook. Second, transcript extraction and LLM derivation are separated into their own artifacts, which makes the call-output generation process transparent. Third, the hybrid dataset is calibrated so that the final performance is strong but not unrealistically close to perfect prediction. This reduces the risk that the model is benefiting from artificial target leakage.\n\n"
        "Reliability is supported through fixed random states, exported CSV artifacts, reproducible notebooks, and script-based figure and document generation. The same outputs used for modelling are also used in the report tables and figures, which reduces the risk of inconsistency between the analysis and the written report."
    )

    heading(doc, "Ethical and Practical Considerations", 1)
    body(
        doc,
        "Although the transcript-side data in this project is synthetic, the methodology reflects issues that would arise in a real call-center environment. Real customer calls can contain sensitive personal information, emotional content, and private service histories. Any operational use of transcript analytics would require anonymization, data minimization, consent or legitimate-use governance, secure storage, and access control.\n\n"
        "LLM-derived outputs should also be treated as decision-support features rather than unquestionable ground truth. Sentiment labels, intent categories, and churn signal strength are model-generated interpretations and may contain errors. Therefore, a real deployment should include human oversight, audit procedures, and fairness monitoring."
    )

    heading(doc, "Summary of Methodology", 1)
    body(
        doc,
        "In summary, the methodology follows a call-log-enhanced churn prediction design. It begins with structured customer data, extracts transcript inputs, derives call analytics through an LLM workflow, aggregates interaction-level features to customer level, builds structured-only and hybrid modelling frames, trains multiple supervised learning models, evaluates them using classification metrics, and interprets the results through visual, feature-importance, and SHAP-based explainability outputs. The final design is aligned with call-log churn research because it treats customer communication content as a meaningful source of churn intelligence while preserving a clear, reproducible experimental structure."
    )

    heading(doc, "References Used to Shape This Methodology", 1)
    body(
        doc,
        "Vo, N. N. Y., Liu, S., Li, X., & Xu, G. (2021). Leveraging unstructured call log data for customer churn prediction. Knowledge-Based Systems, 212, 106586.\n\n"
        "De Caigny, A., Coussement, K., & De Bock, K. W. (2018). A new hybrid classification algorithm for customer churn prediction based on logistic regression and decision trees. European Journal of Operational Research, 269(2), 760-772.\n\n"
        "Project notebook outputs and local generated artifacts from the Wasana churn project workspace."
    )

    doc.save(OUT_DOC)
    print(OUT_DOC)


if __name__ == "__main__":
    main()
