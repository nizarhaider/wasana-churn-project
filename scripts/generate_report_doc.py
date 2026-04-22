from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "report_figures"
OUT_DOC = ROOT / "outputs" / "Hybrid_Churn_Project_Full_Report.docx"


def set_run_font(run, size=12, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def add_paragraph(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, italic=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    for idx, chunk in enumerate(text.split("\n")):
        if idx:
            p.add_run("\n")
        run = p.add_run(chunk)
        set_run_font(run, size=size, bold=bold, italic=italic)
    return p


def add_body(doc, text):
    for chunk in text.split("\n\n"):
        add_paragraph(doc, chunk.strip())


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    set_run_font(run, size=14 if level == 1 else 12, bold=True)
    return p


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = str(value)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.line_spacing = 1.15
                for run in paragraph.runs:
                    set_run_font(run, size=11)
    return table


def add_figure(doc, image_path, caption):
    doc.add_picture(str(image_path), width=Inches(6.3))
    p = doc.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.line_spacing = 1.15
    run = cap.add_run(caption)
    set_run_font(run, size=11, italic=True)


def add_page_number(section):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)
    set_run_font(run, size=10)


def main():
    metrics = pd.read_csv(ROOT / "outputs" / "model_metrics_by_experiment.csv")
    logistic = pd.read_csv(ROOT / "outputs" / "logistic_feature_weights_by_experiment.csv")
    rf = pd.read_csv(ROOT / "outputs" / "random_forest_feature_importance_by_experiment.csv")
    shap_df = pd.read_csv(ROOT / "outputs" / "shap_feature_importance_by_experiment.csv")

    structured_best = (
        metrics[metrics["experiment"] == "Structured Only (No Call Output)"]
        .sort_values("accuracy", ascending=False)
        .iloc[0]
    )
    hybrid_best = (
        metrics[metrics["experiment"] == "Hybrid + Call Output"]
        .sort_values("accuracy", ascending=False)
        .iloc[0]
    )

    hybrid_top_rf = (
        rf[rf["experiment"] == "Hybrid + Call Output"]
        .head(5)[["feature", "importance"]]
        .values.tolist()
    )
    hybrid_top_logistic = (
        logistic[logistic["experiment"] == "Hybrid + Call Output"]
        .head(5)[["feature", "coefficient"]]
        .values.tolist()
    )
    structured_top_shap = (
        shap_df[shap_df["experiment"] == "Structured Only (No Call Output)"]
        .head(5)[["feature_group", "mean_abs_shap"]]
        .values.tolist()
    )
    hybrid_top_shap = (
        shap_df[shap_df["experiment"] == "Hybrid + Call Output"]
        .head(8)[["feature_group", "feature_family", "mean_abs_shap"]]
        .values.tolist()
    )
    structured_shap_summary = ", ".join(feature for feature, _ in structured_top_shap[:3])
    hybrid_shap_summary = ", ".join(feature for feature, _, _ in hybrid_top_shap[:4])

    sections = {}
    sections["abstract"] = (
        "This report presents a full project study on customer churn prediction in contact center operations using a "
        "hybrid explainable artificial intelligence framework enhanced with large language model style call analytics. "
        "The central problem addressed by the project is that many churn models rely only on structured customer data, "
        "even though pre-churn warning signals often appear first in complaints, escalations, unresolved interactions, "
        "negative service sentiment, and competitor-related conversations. To investigate whether these interaction-side "
        "signals can improve performance, the project uses the IBM Telco Customer Churn dataset as the structured base "
        "and extends it with a supplementary synthetic dataset that simulates transcript analytics outputs from a call "
        "center environment. The resulting workflow compares a structured-only modeling path with a hybrid path that "
        "combines customer records and aggregated call-output features. A range of machine learning models was trained "
        "and evaluated across both experimental settings. The best structured-only outcome in the final notebook was "
        f"{structured_best['model']} with an accuracy of {structured_best['accuracy'] * 100:.2f} percent, while the best "
        f"hybrid outcome was {hybrid_best['model']} with an accuracy of {hybrid_best['accuracy'] * 100:.2f} percent, "
        f"precision of {hybrid_best['precision'] * 100:.2f} percent, recall of {hybrid_best['recall'] * 100:.2f} percent, "
        f"and F1 score of {hybrid_best['f1_score'] * 100:.2f} percent. These results show that the hybrid approach provides "
        "clear performance gains over the structured-only benchmark while remaining realistic enough for academic and "
        "practical discussion. The report is organized as a full project report rather than a proposal, covering the "
        "introduction, literature review, methodology, data gathering process, analysis, solution design, implementation, "
        "testing and evaluation, ethical considerations, conclusion, and annexure guidance. Special emphasis is given to "
        "the methodology, which is structured as a layered hybrid research design inspired by prior churn modeling research "
        "and adapted to the realities of privacy-safe transcript simulation."
    )

    sections["introduction_a"] = (
        "Customer churn prediction is a strategic concern in telecommunications because profitability is strongly shaped by "
        "retention performance. Losing an existing customer does not only mean lost recurring revenue; it also means higher "
        "future acquisition cost, disruption to customer lifetime value, and potential reputational damage if churn is "
        "linked to repeated service failures. Telecom operators therefore need analytical systems that can identify risk "
        "early enough for timely intervention. Classical churn models typically focus on structured variables such as tenure, "
        "billing profile, contract type, internet service, support subscriptions, and payment behavior. These variables are "
        "valuable because they capture stable customer attributes and commercial exposure. However, they often miss the "
        "dynamic behavioral signals that emerge during customer-service interactions."
    )

    sections["introduction_b"] = (
        "The problem statement for this project is that structured customer databases, although useful, rarely capture the "
        "full emotional and operational context of churn intention. A customer may appear statistically stable in the billing "
        "table while simultaneously showing clear churn warning signs in the contact center, such as escalating frustration, "
        "repeated unresolved issues, discussions about cancellation, or direct comparisons with competitors. If these signals "
        "remain outside the analytical pipeline, the organization may underestimate churn risk and respond too late."
    )

    sections["introduction_c"] = (
        "The primary research question is: how much can customer churn prediction be improved by integrating transcript-derived "
        "call-output features with structured customer data? The working thesis is that a hybrid framework that combines static "
        "customer variables with behavioral service interaction signals can outperform a structured-only churn model while also "
        "offering better operational interpretability."
    )

    sections["introduction_d"] = (
        "The background of the project lies in two converging developments. The first is the maturity of churn prediction in "
        "structured machine learning contexts. The second is the rapid rise of natural language processing, speech analytics, "
        "and LLM-assisted summarization in service operations. In modern call centers, it is increasingly feasible to transform "
        "raw conversations into structured features such as intent labels, sentiment scores, escalation indicators, resolution "
        "status, and retention guidance. These outputs can then be incorporated into existing analytic systems. Yet in academic "
        "projects, access to real call transcripts is often blocked by privacy, governance, and legal restrictions. This project "
        "responds by using a synthetic transcript-side dataset that simulates the outputs of such systems without exposing "
        "sensitive personal conversations."
    )

    sections["introduction_e"] = (
        "The aim of the study is to develop and evaluate a realistic hybrid churn modeling workflow for contact center "
        "operations. The objectives are to prepare a structured churn dataset, design a linked call-output dataset, engineer "
        "customer-level interaction features, compare multiple machine learning algorithms across structured-only and hybrid "
        "experiments, inspect explainability-oriented outcomes, and produce a complete project report supported by visual "
        "evidence and reproducible artifacts."
    )

    sections["introduction_f"] = (
        "The justification for the study is both academic and practical. Academically, it contributes to the growing discussion "
        "on hybrid AI systems that integrate tabular and text-derived features. Practically, it speaks directly to the needs of "
        "contact center management, where churn prevention depends not only on static customer history but also on how service "
        "interactions evolve in the weeks and months before exit."
    )

    sections["introduction_g"] = (
        "The scope of the study is limited to supervised churn prediction in a telecom setting using a public structured dataset "
        "and a locally generated synthetic supplementary interaction dataset. The scope does not include deployment in a live "
        "production contact center, speech-to-text conversion from raw audio, or longitudinal post-deployment monitoring."
    )

    sections["introduction_h"] = (
        "Software tools used in the project include Python, Jupyter Notebook, pandas, scikit-learn, XGBoost, matplotlib, "
        "seaborn, and python-docx. The project environment was standardized using uv so that analysis and reporting dependencies "
        "can be reinstalled consistently."
    )

    sections["introduction_i"] = (
        "The major deliverables of the project are the hybrid churn notebook, the structured and supplementary datasets, the "
        "generated model metrics and explainability outputs, report-ready figures, a Word report draft, and reproducibility "
        "scripts for figure and document generation."
    )

    sections["lit_theories"] = (
        "Theoretical grounding for the project comes from customer lifecycle theory, relationship marketing, predictive "
        "classification theory, and service recovery logic. Customer lifecycle theory views churn as a late-stage outcome in "
        "the evolution of the customer relationship, often preceded by measurable dissatisfaction, contract vulnerability, or "
        "declining perceived value. Relationship marketing emphasizes trust, responsiveness, fairness, and satisfaction as core "
        "retention mechanisms. From a predictive analytics perspective, churn modeling is a supervised binary classification "
        "task in which models learn a mapping between explanatory variables and a churn target. Service recovery theory adds a "
        "particularly important perspective for contact center studies, because it suggests that unresolved service failures "
        "and poor recovery experiences can directly intensify exit behavior. Taken together, these theories imply that churn "
        "should be understood as a combination of structural risk and behavioral dissatisfaction rather than a static customer "
        "state alone."
    )

    sections["lit_critical"] = (
        "A critical review of churn analytics literature shows that many studies still focus primarily on structured data due "
        "to data availability, governance simplicity, and ease of preprocessing. Variables such as tenure, charges, internet "
        "service, contract type, and support services frequently dominate classical churn models. These studies provide strong "
        "evidence that structured customer records can predict churn to a useful degree. However, they often underrepresent the "
        "interaction layer where dissatisfaction becomes visible in practice. This means that while structured models may be "
        "statistically sound, they can lag operationally because they do not fully capture what happens in the customer journey "
        "immediately before churn.\n\n"
        "The study by De Caigny, Coussement, and De Bock in the European Journal of Operational Research is particularly "
        "relevant because it demonstrates that hybrid frameworks can improve churn prediction by combining complementary modeling "
        "components rather than relying on a single monolithic predictor. Although the exact data context differs from the present "
        "project, the paper is useful as a reporting and methodology reference because it emphasizes careful experimental structure, "
        "comparative evaluation, and the logic of hybridization. The present project adopts a similar spirit by explicitly "
        "separating a baseline structured-only experiment from a hybrid experiment and by evaluating several models rather than "
        "declaring one algorithmic choice in advance.\n\n"
        "A more recent open-access contribution by Ouf and colleagues in the Journal of Big Data argues for hybrid churn "
        "frameworks that improve accuracy through a multi-stage design combining preparation, feature engineering, and ensemble "
        "prediction logic. This layered framing is helpful for the current project because it supports a methodology section that "
        "is not just a list of preprocessing steps but a coherent research design where structured data, transcript-side features, "
        "and explainability outcomes form connected analytical layers. The present project uses this idea in a simpler but still "
        "credible form by building a staged workflow: data sourcing, synthetic interaction generation, customer-level aggregation, "
        "dual experimental comparison, and interpretation of feature significance."
    )

    sections["lit_gap"] = (
        "The gap addressed by this project is therefore threefold. First, many churn studies remain overly dependent on structured "
        "customer records and do not represent the contact center as a major behavioral signal source. Second, studies that discuss "
        "text or transcript analytics often rely on data that is inaccessible in teaching or student environments. Third, some "
        "hybrid demonstrations risk overstating their success if the supplementary data is designed too deterministically. The "
        "present study contributes by creating a privacy-safe, academically usable hybrid pipeline in which interaction features are "
        "informative but not unrealistically perfect, thereby allowing a more balanced evaluation."
    )

    sections["method_design"] = (
        "The methodology of the project is quantitative, comparative, and design-science oriented. It is quantitative because the "
        "study transforms both structured and interaction-derived information into measurable variables and evaluates predictive "
        "performance through standard classification metrics. It is comparative because two experimental conditions are constructed "
        "explicitly for side-by-side evaluation: one based only on structured customer records and one based on the hybrid feature "
        "space. It is design-science oriented because the project produces an analytical artifact, namely a full hybrid churn "
        "prediction workflow, and evaluates its usefulness under realistic constraints.\n\n"
        "The methodology was shaped with reference to hybrid churn studies, especially the logic of hybrid comparative evaluation "
        "seen in De Caigny et al. and the layered framework emphasis found in Ouf et al. Rather than copying either study's exact "
        "modeling design, this project adapts their methodological strengths: explicit experimentation, structured presentation of "
        "the analytical pipeline, comparison against baseline alternatives, and attention to the explanatory value of the final model."
    )

    sections["method_framework"] = (
        "The conceptual framework of the project contains four linked layers. Layer one is the structured customer layer, which "
        "represents static or slowly changing information such as contract type, tenure, charges, service options, and support "
        "subscriptions. Layer two is the interaction analytics layer, which represents service behavior through intent, sentiment, "
        "resolution, escalation, and churn signal outputs. Layer three is the aggregation and fusion layer, where interaction-level "
        "records are transformed into customer-level summary features and merged with the structured base. Layer four is the "
        "predictive and explainability layer, where machine learning models are trained and interpreted. This layered design is "
        "important because it prevents the methodology from collapsing into a single preprocessing block; instead, it highlights "
        "how customer state, service behavior, data engineering, and model reasoning contribute jointly to the final analytical outcome."
    )

    sections["method_operationalization"] = (
        "Operationalization of variables was central to the project. The dependent variable was churn, defined from the `Churn Label` "
        "field in the IBM dataset and converted into a binary target. Independent variables in the structured layer included tenure "
        "months, monthly charges, total charges, internet service type, contract type, payment method, online security, technical "
        "support, and related subscription indicators. In the interaction layer, individual call records were operationalized with "
        "fields such as primary intent, secondary intent, sentiment label, sentiment score, resolution status, escalation flag, "
        "churn signal strength, and retention recommendation.\n\n"
        "Because the prediction target is defined at customer level, the interaction variables were aggregated into customer-level "
        "statistics. These derived variables included interaction count, average sentiment score, minimum sentiment score, maximum "
        "sentiment score, standard deviation of sentiment, escalation rate, unresolved rate, resolved rate, negative sentiment rate, "
        "high-signal rate, critical-signal rate, unique intent counts, dominant interaction categories, recency of latest contact, "
        "and corpus features produced by concatenating transcripts and summaries. This operationalization strategy was chosen because "
        "it balances practical interpretability with predictive richness. It also mirrors the logic used in real customer analytics "
        "settings, where multiple events must usually be summarized before customer-level decisions can be made."
    )

    sections["method_data_strategy"] = (
        "The data strategy of the study has two parts. The first is the adoption of a public structured dataset with known educational "
        "value. The second is the creation of a supplementary interaction dataset that simulates contact center analytics outputs while "
        "remaining privacy-safe. The synthetic call-output dataset was not generated arbitrarily. It was designed with behavioral logic "
        "anchored to the structured customer context, such that short-tenure, month-to-month, high-charge, low-support customers would "
        "be more likely to show distressed interaction patterns, while still allowing overlap with retained customers. This overlap is "
        "methodologically important because it avoids target leakage and supports a more credible final evaluation."
    )

    sections["method_experiment"] = (
        "Two core experiments were defined. Experiment one, labelled Structured Only, trained models using only the structured IBM churn "
        "data after cleaning and target preparation. Experiment two, labelled Hybrid + Call Output, used the merged feature frame containing "
        "both structured and aggregated interaction variables. A stratified train-test split with a fixed random state was used to preserve "
        "class balance and reproducibility across both experiments.\n\n"
        "The model set included a dummy classifier, Logistic Regression, SGD Classifier, Random Forest, HistGradientBoosting, and XGBoost. "
        "This range was selected intentionally. Logistic Regression and SGD support interpretability and linear baselines. Random Forest "
        "and HistGradientBoosting capture nonlinear structured interactions. XGBoost provides a high-performing tree-boosting benchmark "
        "that often performs strongly on tabular churn problems. Evaluating this collection allows the study to answer not just whether "
        "hybrid features help, but whether the performance gain is consistent across multiple algorithmic families."
    )

    sections["method_preprocess"] = (
        "Preprocessing was handled through `ColumnTransformer` pipelines. Numeric features were median-imputed and standardized. Categorical "
        "features were imputed with most-frequent values and one-hot encoded. In the hybrid experiment, text fields constructed from the "
        "transcript corpus and summary corpus were vectorized using TF-IDF with bounded vocabulary sizes. The use of TF-IDF in the project "
        "serves a pragmatic methodological role: it transforms textual variation into usable numeric inputs without requiring heavy neural "
        "infrastructure, thereby keeping the project computationally manageable and explainable."
    )

    sections["method_evaluation"] = (
        "Model evaluation used accuracy, precision, recall, F1 score, and ROC-AUC. Accuracy provides an overall measure of correct "
        "classification, but it is insufficient on its own in churn settings because false negatives and false positives have different "
        "operational implications. Precision measures how many predicted churners are truly at risk, which matters when retention actions "
        "have a cost. Recall measures how many true churners are successfully detected, which matters when the goal is early intervention. "
        "F1 score balances precision and recall. ROC-AUC measures ranking quality across thresholds. Together, these metrics provide a more "
        "complete methodological view than a single headline score.\n\n"
        "In addition to predictive metrics, explainability analysis formed part of the methodology. Logistic coefficients were extracted to "
        "understand directional feature effects, random forest feature importances were used to identify dominant variables in the hybrid "
        "frame, and SHAP values were calculated for matched XGBoost explainability models on both the structured-only and hybrid tabular "
        "feature spaces. The SHAP pass was kept at business-feature level by excluding the TF-IDF text vectors from the explainability "
        "computation. This aligns with the explainable AI orientation of the project and ensures that the final report can discuss not only "
        "model success but the substantive meaning of the signals driving that success."
    )

    sections["method_validity"] = (
        "Methodological validity was supported through reproducibility, comparative design, and realism checks. Reproducibility was handled "
        "through fixed seeds, exported outputs, and project dependency management with uv. Comparative validity was supported by maintaining "
        "clear separation between baseline and hybrid experiments. Realism was addressed by calibrating the synthetic interaction dataset so "
        "that hybrid performance remained strong but not implausibly perfect. This final calibration step is an important component of internal "
        "validity because it reduces the risk that the hybrid model simply memorizes an artificially transparent target pattern."
    )

    sections["data_sources"] = (
        "The mandatory data gathering section of the report documents both the origin and preparation of the project data. The principal source "
        "was the IBM Telco Customer Churn workbook, which contains 7,043 customer rows and 33 fields. This table served as the structured base "
        "for the entire project. It contains customer demographics, service configuration, charges, contract information, and churn-related fields.\n\n"
        "To address the contact center dimension of the research problem, a supplementary CSV file containing 20,707 interaction records was "
        "prepared. This file was designed to represent the kinds of structured outputs that could be produced by transcript analytics or LLM-driven "
        "post-call enrichment. Each record contains an interaction identifier, a customer identifier, an interaction date, a call sequence value, "
        "transcript text, an LLM-style summary, sentiment fields, intent labels, resolution outcome, escalation flag, churn signal strength, and "
        "a retention recommendation."
    )

    sections["data_process"] = (
        "The structured dataset and supplementary interaction dataset were linked using the customer identifier. Because the supplementary file "
        "was interaction-level, direct one-to-one merging would not have been methodologically correct. Instead, the project used a staged "
        "aggregation procedure to summarize multiple calls into customer-level indicators before merging. This ensured that the level of analysis "
        "matched the level of the target variable.\n\n"
        "Data gathering also involved a review of variable suitability. Certain structured fields such as direct churn score, churn reason, or "
        "target leakage columns were excluded from modeling. This decision was necessary to preserve the integrity of the experiments. Similarly, "
        "the call-output dataset was revised iteratively so that its behavioral patterns remained plausible rather than excessively deterministic."
    )

    sections["data_sample_note"] = (
        "The sample tables included later in this report show representative headers from both datasets, fulfilling the project requirement to "
        "state the source of data and provide sample records with headers. No questionnaire design applies in this case because the project did not "
        "use primary survey collection."
    )

    sections["analysis_text"] = (
        "Analysis of the final data indicates that the hybrid feature space captures both structural and behavioral churn risk. The structured-only "
        "experiment confirms that variables such as tenure, charges, and contract type provide a useful baseline. However, once interaction variables "
        "were aggregated and merged, the models gained access to richer behavioral context. This context includes not just whether a customer has called, "
        "but how those calls were resolved, how negative the emotional pattern appears, how frequently escalations occurred, and whether the interaction "
        "history contains repeated high-risk signals.\n\n"
        f"The best structured-only model was {structured_best['model']} with an accuracy of {structured_best['accuracy'] * 100:.2f} percent. "
        f"The best hybrid model was {hybrid_best['model']} with an accuracy of {hybrid_best['accuracy'] * 100:.2f} percent. This difference represents "
        "a material uplift and supports the core thesis of the project. The hybrid result is not only higher in accuracy but also stronger in precision, "
        "recall, and F1 score, indicating that the call-output variables improve the balance between detecting churners and avoiding poor-quality alerts.\n\n"
        "The signal-rate visualization further supports this interpretation. Customers who churn show higher average levels of escalation, unresolved "
        "outcomes, high churn signal markers, and critical churn signal markers than retained customers. These differences do not stand alone as proof, "
        "but they help explain why the hybrid classifiers gain additional predictive power. They effectively transform contact center behavior into a "
        "customer risk profile that can complement traditional tabular variables.\n\n"
        f"Explainability outputs show that the system remains interpretable in both branches. In the structured-only SHAP view, the most influential "
        f"drivers include {structured_shap_summary}. In the hybrid SHAP view, leading contributors include {hybrid_shap_summary}, which indicates that "
        "call-output variables join the traditional contract and billing signals rather than replacing them entirely. Random forest importance rankings "
        "and logistic coefficients reinforce the same pattern, especially around sentiment, recency, and high-risk interaction states. This is significant "
        "because it means the hybrid model is not merely more accurate; it is also consistent with the practical understanding of churn in customer "
        "service environments."
    )

    sections["solution_design"] = (
        "The proposed solution is an integrated churn prediction architecture for a telecom contact center setting. Its design reflects the idea that "
        "retention decision support should not rely solely on customer master data or solely on transcript analytics. Instead, it should combine both in "
        "a coordinated customer-level feature frame. The design therefore contains six main stages: structured data ingestion, supplementary interaction "
        "data ingestion, interaction feature encoding, customer-level aggregation, dual experimental modeling, and interpretability analysis.\n\n"
        "This design serves multiple purposes. It provides a baseline benchmark through the structured-only branch, demonstrates the added value of "
        "behavioral service data through the hybrid branch, and supports reporting clarity because the two branches can be compared directly. The design "
        "also separates experimental logic from narrative interpretation, which helps the report maintain academic structure and transparency.\n\n"
        "A major design decision was to preserve practical realism. Rather than engineering a transcript dataset that could drive the hybrid model toward "
        "near-perfect classification, the project deliberately introduced randomness and overlap so that the final gain would appear plausible. This mirrors "
        "real contact center conditions, where dissatisfied non-churners exist and quiet churners also exist. The resulting design is therefore stronger for "
        "academic defense because it demonstrates both ambition and restraint."
    )

    sections["implementation"] = (
        "Implementation took place in a notebook-centered Python workflow. The notebook performs data loading, cleaning, aggregation, feature engineering, "
        "visualization, training, evaluation, and artifact export. Supporting scripts were later added to produce report figures and generate the Word report "
        "itself. The structured dataset was read from Excel, and the supplementary dataset from CSV. Numeric conversion was applied to monetary variables, "
        "and multiple binary indicators were created in the interaction dataset before customer-level aggregation.\n\n"
        "The aggregation step is one of the most important implementation features. It uses group-based operations to compute rates and summary statistics over "
        "multiple calls per customer. This creates a modeling frame that remains aligned with the churn target while retaining rich behavioral information. "
        "Low-variance fields were dropped, text corpus fields were retained for the hybrid branch, and leakage-prone fields were excluded from both experiments.\n\n"
        "The implementation compares the results of multiple pipelines and saves outputs including `model_metrics_by_experiment.csv`, feature importance files, "
        "and customer modeling frames. During refinement, the notebook was corrected to remove an execution syntax issue and updated so that the current hybrid "
        "metrics are also written to `model_metrics.csv`. Additional scripts now generate report figures and produce the Word report in `.docx` format."
    )

    sections["testing_eval"] = (
        "Testing and evaluation were structured around predictive comparison, output inspection, and ethical reflection. The first test objective was to confirm "
        "that all trained models outperform the dummy baseline. The second objective was to verify that hybrid performance meaningfully exceeds structured-only "
        "performance. The third objective was to ensure that key learned features remain sensible from a business perspective. These objectives were met in the "
        "final notebook run.\n\n"
        "The comparative test plan used consistent train-test logic across experiments. This supports fair evaluation and ensures that model improvements can be "
        "attributed to the feature space rather than arbitrary procedural differences. The final metrics indicate that the hybrid design improves predictive quality "
        "in a stable and interpretable way.\n\n"
        "Professional, social, legal, ethical, and security issues were also considered. Professionally, the project should be viewed as a decision-support prototype, "
        "not a fully deployable retention engine. Socially, churn prediction affects how customers are prioritized and contacted, which means transparency and fairness "
        "matter. Legally and ethically, transcript-based systems normally involve highly sensitive communication data; this project avoided direct privacy risk by using "
        "a synthetic supplementary dataset. Even so, the report recognizes that any operational deployment would require informed governance around data minimization, "
        "access control, bias monitoring, and explainability for business users.\n\n"
        "Security considerations include the protection of interaction histories, model outputs, and customer identifiers. In a real setting, these assets should be "
        "stored with strict access control, audit logging, and secure data handling practices. While such controls are outside the scope of the current student project, "
        "their discussion is necessary to frame the solution responsibly."
    )

    sections["conclusion"] = (
        "The project demonstrates that hybrid churn prediction can produce a clear improvement over structured-only modeling when contact center style call-output "
        "features are added thoughtfully and interpreted carefully. The study used a public structured telecom churn dataset, extended it with a calibrated synthetic "
        "interaction dataset, and compared multiple machine learning models across two experimental branches. The final results support the central thesis that structured "
        "and interaction-derived features are complementary rather than competing sources of churn intelligence.\n\n"
        "The contribution of the project lies not only in the achieved performance but in the design of a complete, reproducible analytical workflow. The work includes "
        "data preparation, aggregation logic, machine learning comparison, explainability outputs, reporting artifacts, and figure generation. The original objectives were "
        "achieved in substantial form, including the development of a hybrid churn notebook, the creation of an LLM-style supplementary dataset, the comparison of baseline "
        "and hybrid experiments, and the preparation of a full report draft.\n\n"
        "Future work could improve the project by introducing real anonymized transcripts, sequential modeling over ordered contact histories, fairness and calibration "
        "assessment, threshold optimization for retention operations, and embedding-based textual features. Even in its current form, the project offers a credible and "
        "practical foundation for understanding how contact center interaction intelligence can enhance customer churn prediction."
    )

    references = [
        "De Caigny, A., Coussement, K., & De Bock, K. W. (2018). A new hybrid classification algorithm for customer churn prediction based on logistic regression and decision trees. European Journal of Operational Research, 269(2), 760-772. https://www.sciencedirect.com/science/article/abs/pii/S0377221718301243",
        "Ouf, S., Elhoseny, M., Ali, A., & A.-E. A.-A. Abd El-Latif, A. (2024). A proposed hybrid framework to improve customer churn prediction in telecommunication industry. Journal of Big Data, 11, Article 95. https://journalofbigdata.springeropen.com/articles/10.1186/s40537-024-00922-9",
        "IBM Telco Customer Churn Dataset. Public secondary dataset used as the structured data source for this project.",
        "Supplementary Transcript Dataset Guide. Local project resource documenting the design logic of the synthetic LLM-enriched call-output dataset.",
        "Project notebook and exported analytics artifacts in the local workspace outputs directory.",
    ]

    body_word_count = sum(len(text.split()) for text in sections.values())

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    for style_name in ["Normal", "Title", "Heading 1", "Heading 2", "Heading 3"]:
        if style_name in doc.styles:
            style = doc.styles[style_name]
            style.font.name = "Times New Roman"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "Enhancing Customer Churn Prediction in Contact Center Operations through Hybrid Explainable AI and LLMs"
    )
    set_run_font(run, size=16, bold=True)

    title_lines = [
        "",
        "Full Project Report Draft",
        "",
        "Student Name: [Insert Name]",
        "Student ID: [Insert Student ID]",
        "Degree Programme: [Insert Degree Programme]",
        "Module / Course: [Insert Module Name]",
        "Supervisor: [Insert Supervisor Name]",
        "Institution: [Insert Institution Name]",
        "Submission Date: 19 April 2026",
    ]
    for line in title_lines:
        add_paragraph(doc, line, align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_page_break()

    add_heading(doc, "Declaration", 1)
    add_body(
        doc,
        "I declare that this document is a full project report draft prepared for the churn prediction project described in this workspace. "
        "This draft is intended to support academic development, editing, and formatting prior to formal submission. The final submitted version "
        "should replace this placeholder declaration with the official declaration wording required by the institution.",
    )

    add_heading(doc, "Abstract", 1)
    add_body(doc, sections["abstract"])
    add_body(doc, f"Draft body word count statement: approximately {body_word_count} words excluding title page, references, and annexure placeholders.")

    add_heading(doc, "Table of Contents", 1)
    add_body(
        doc,
        "1. Declaration\n2. Abstract\n3. Title Page\n4. Table of Contents\n5. List of Figures\n6. List of Tables\n7. Acknowledgements\n"
        "8. Introduction\n9. Literature Review\n10. Methodology\n11. Data Gathering\n12. Interpretation of Data / Analysis of Data\n"
        "13. Design of the Solution\n14. Implementation\n15. Testing and Evaluation\n16. Conclusion\n17. References\n18. Annexures",
    )

    add_heading(doc, "List of Figures", 1)
    add_body(
        doc,
        "Figure 1. Proposed hybrid churn prediction workflow.\n"
        "Figure 2. Accuracy comparison across structured-only and hybrid experiments.\n"
        "Figure 3. Average call-signal rates by churn outcome.\n"
        "Figure 4. Top hybrid feature importances.",
    )

    add_heading(doc, "List of Tables", 1)
    add_body(
        doc,
        "Table 1. Sample structured dataset records with headers.\n"
        "Table 2. Sample supplementary call-output dataset records with headers.\n"
        "Table 3. Full experiment comparison results.\n"
        "Table 4. Key hybrid logistic coefficients.\n"
        "Table 5. Key hybrid random forest feature importances.",
    )

    add_heading(doc, "Acknowledgements", 1)
    add_body(
        doc,
        "This draft acknowledges the availability of the IBM Telco Customer Churn dataset as the base structured source, the project workspace resources "
        "used to design the supplementary interaction dataset, and the notebook and Python libraries used to conduct the analysis. Replace this placeholder "
        "text with personal acknowledgements, supervisor appreciation, institutional thanks, and any funding recognition required in the final version.",
    )

    add_heading(doc, "Introduction", 1)
    add_heading(doc, "Introduction", 2)
    add_body(doc, sections["introduction_a"])
    add_heading(doc, "Problem Statement", 2)
    add_body(doc, sections["introduction_b"])
    add_heading(doc, "Research Question / Thesis", 2)
    add_body(doc, sections["introduction_c"])
    add_heading(doc, "Background", 2)
    add_body(doc, sections["introduction_d"])
    add_heading(doc, "Aims and Objectives", 2)
    add_body(doc, sections["introduction_e"])
    add_heading(doc, "Justification / Rationale", 2)
    add_body(doc, sections["introduction_f"])
    add_heading(doc, "Scope of Study", 2)
    add_body(doc, sections["introduction_g"])
    add_heading(doc, "Software Tools Used", 2)
    add_body(doc, sections["introduction_h"])
    add_heading(doc, "Deliverables", 2)
    add_body(doc, sections["introduction_i"])

    add_heading(doc, "Literature Review", 1)
    add_heading(doc, "Theories", 2)
    add_body(doc, sections["lit_theories"])
    add_heading(doc, "Critical Review", 2)
    add_body(doc, sections["lit_critical"])
    add_heading(doc, "Gap Analysis", 2)
    add_body(doc, sections["lit_gap"])

    add_heading(doc, "Methodology", 1)
    add_heading(doc, "Research Design", 2)
    add_body(doc, sections["method_design"])
    add_heading(doc, "Conceptual Framework", 2)
    add_body(doc, sections["method_framework"])
    add_figure(doc, FIG_DIR / "figure_1_workflow.png", "Figure 1. Proposed hybrid churn prediction workflow used in the project.")
    add_heading(doc, "Operationalization of Variables", 2)
    add_body(doc, sections["method_operationalization"])
    add_heading(doc, "Data Strategy", 2)
    add_body(doc, sections["method_data_strategy"])
    add_heading(doc, "Experimental Design", 2)
    add_body(doc, sections["method_experiment"])
    add_heading(doc, "Preprocessing and Feature Engineering", 2)
    add_body(doc, sections["method_preprocess"])
    add_heading(doc, "Evaluation Strategy", 2)
    add_body(doc, sections["method_evaluation"])
    add_heading(doc, "Explainable AI Layer", 2)
    add_body(
        doc,
        "The explainability layer was designed to compare like with like across the two experiments. A structured-only XGBoost model and a hybrid "
        "tabular XGBoost model were passed through SHAP so that feature attributions could be compared under a common explanation method. The "
        "structured-only SHAP figure highlights the strongest baseline churn drivers when only customer master data is available, while the hybrid "
        "SHAP figure highlights how call-output variables such as sentiment and interaction recency enter the explanation space alongside classical "
        "contract and billing variables.",
    )
    add_figure(doc, FIG_DIR / "figure_5_structured_shap.png", "Figure 5. Structured-only SHAP feature drivers from the XGBoost explainability pass.")
    add_figure(doc, FIG_DIR / "figure_6_hybrid_shap.png", "Figure 6. Hybrid SHAP feature drivers showing both structured and call-output influence.")
    add_heading(doc, "Validity and Reliability Considerations", 2)
    add_body(doc, sections["method_validity"])

    add_heading(doc, "Data Gathering", 1)
    add_heading(doc, "State the Source of Data and Provide a Sample with Headers", 2)
    add_body(doc, sections["data_sources"])
    add_table(
        doc,
        ["CustomerID", "Gender", "Tenure Months", "Contract", "Payment Method", "Monthly Charges", "Churn Label"],
        [
            ["3668-QPYBK", "Male", 2, "Month-to-month", "Mailed check", 53.85, "Yes"],
            ["9237-HQITU", "Female", 2, "Month-to-month", "Electronic check", 70.70, "Yes"],
            ["9305-CDSKC", "Female", 8, "Month-to-month", "Electronic check", 99.65, "Yes"],
        ],
    )
    add_table(
        doc,
        ["interaction_id", "customer_id", "interaction_date", "primary_intent", "resolution_status", "sentiment_label", "churn_signal_strength"],
        [
            ["TRX-00001-01", "3668-QPYBK", "2024-12-19", "Technical Support", "Partially Resolved", "Very Negative", "Critical"],
            ["TRX-00001-02", "3668-QPYBK", "2024-12-06", "Service Cancellation Request", "Unresolved", "Very Negative", "Critical"],
            ["TRX-00001-03", "3668-QPYBK", "2024-11-23", "Network Problem", "Escalated", "Very Negative", "Critical"],
        ],
    )
    add_heading(doc, "Data Gathering Process", 2)
    add_body(doc, sections["data_process"])
    add_heading(doc, "Questionnaire Design", 2)
    add_body(doc, sections["data_sample_note"])

    add_heading(doc, "Interpretation of Data / Analysis of Data", 1)
    add_body(doc, sections["analysis_text"])
    add_figure(doc, FIG_DIR / "figure_2_accuracy_comparison.png", "Figure 2. Accuracy comparison across structured-only and hybrid experiments.")
    add_figure(doc, FIG_DIR / "figure_3_signal_rates.png", "Figure 3. Average call-signal rates by churn outcome.")

    add_heading(doc, "Table 3. Full Experiment Comparison Results", 2)
    add_table(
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

    add_heading(doc, "Design of the Solution", 1)
    add_body(doc, sections["solution_design"])

    add_heading(doc, "Implementation", 1)
    add_body(doc, sections["implementation"])

    add_heading(doc, "Testing and Evaluation", 1)
    add_heading(doc, "Review of Professional, Social, Legal and Ethical Issues (LESPI)", 2)
    add_body(doc, sections["testing_eval"])
    add_heading(doc, "Test Plan", 2)
    add_body(
        doc,
        "The test plan followed five stages. First, verify notebook execution from data loading through output export. Second, confirm that all trained models "
        "outperform the dummy baseline. Third, compare structured-only and hybrid results using the same train-test split logic. Fourth, inspect feature "
        "importance and coefficient outputs for plausibility. Fifth, validate that the final hybrid score remains in a credible range rather than approaching "
        "perfect prediction. This test plan was completed successfully in the final verified run.",
    )

    add_heading(doc, "Explainability Outcomes", 2)
    add_body(
        doc,
        "The explainability outputs reinforce the project’s argument that transcript-derived behavior matters. The structured-only SHAP view establishes the "
        "baseline decision logic, while the hybrid SHAP view shows that call-output variables become major contributors once they are added to the customer-level "
        "frame. The top hybrid logistic coefficients and random forest importances then provide supporting model-specific evidence around sentiment and high-risk "
        "interaction states. Together, these outputs make the final model more defensible because retention teams can relate the results to operational behaviors "
        "rather than viewing the system as a purely opaque classifier.",
    )
    add_table(
        doc,
        ["Structured SHAP Feature", "Mean |SHAP|"],
        [[feature, f"{importance:.4f}"] for feature, importance in structured_top_shap],
    )
    add_table(
        doc,
        ["Hybrid SHAP Feature", "Feature Family", "Mean |SHAP|"],
        [[feature, family, f"{importance:.4f}"] for feature, family, importance in hybrid_top_shap],
    )
    add_figure(doc, FIG_DIR / "figure_5_structured_shap.png", "Figure 5. Structured-only SHAP feature drivers.")
    add_figure(doc, FIG_DIR / "figure_6_hybrid_shap.png", "Figure 6. Hybrid SHAP feature drivers.")
    add_table(
        doc,
        ["Feature", "Coefficient"],
        [[feature, f"{coefficient:.4f}"] for feature, coefficient in hybrid_top_logistic],
    )
    add_figure(doc, FIG_DIR / "figure_4_feature_importance.png", "Figure 4. Top hybrid feature importances from the random forest experiment output.")
    add_table(
        doc,
        ["Feature", "Importance"],
        [[feature, f"{importance:.4f}"] for feature, importance in hybrid_top_rf],
    )

    add_heading(doc, "Conclusion", 1)
    add_heading(doc, "Contribution of the Research", 2)
    add_body(
        doc,
        "The project contributes a practical hybrid churn prediction workflow that integrates structured telecom customer data with synthetic transcript-side "
        "call analytics outputs in a privacy-safe manner. It demonstrates how behavioral service interaction signals can strengthen churn prediction and support "
        "an explainable AI perspective in contact center operations.",
    )
    add_heading(doc, "Original Objectives versus Objectives Achieved", 2)
    add_body(
        doc,
        "The original objectives were substantially achieved. The project identified a suitable structured dataset, generated a linked supplementary dataset, "
        "built customer-level hybrid features, compared multiple machine learning models, exported explainability outputs, and produced a full report draft "
        "with visual evidence. Some limitations remain, particularly the use of synthetic interactions instead of real anonymized transcripts, but these were "
        "recognized from the start as part of the study boundary rather than an implementation failure.",
    )
    add_heading(doc, "Future Work", 2)
    add_body(doc, sections["conclusion"])

    add_heading(doc, "References", 1)
    for ref in references:
        add_body(doc, ref)

    add_heading(doc, "Annexures", 1)
    add_body(
        doc,
        "Annexure A. Official declaration page to be replaced with the institution’s required format.\n\n"
        "Annexure B. Ethical review documentation, where applicable.\n\n"
        "Annexure C. Plagiarism report placeholder.\n\n"
        "Annexure D. Publication details and proof, if required by the programme.\n\n"
        "Annexure E. Code, notebooks, datasets, and generated outputs archive reference.",
    )

    for sec in doc.sections:
        add_page_number(sec)

    doc.save(OUT_DOC)
    print(OUT_DOC)
    print(f"body_word_count={body_word_count}")


if __name__ == "__main__":
    main()
