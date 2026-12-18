# Credit Report Review Prioritization

## Project Overview

This project is a machine-learning proof of concept for helping a credit advisor review bureau records faster. The system organizes structured credit information, creates useful financial features, assigns a review-priority score, and presents the result in a form that can support manual review.

The model is not designed to declare that a credit-report entry is correct or incorrect. Its purpose is to prioritize records that may deserve closer attention.

## Business Problem

A credit advisor may need to inspect many fields across multiple bureau records for the same customer. Manual review can be slow when the report contains several active and closed accounts, outstanding balances, missing values, stale updates, overdue information, and different credit types.

The prototype reduces this workload by converting bureau records into a consistent set of features and ranking records by review priority.

## Dataset

The notebook uses `bureau.csv` from the public Home Credit Default Risk dataset mirror on Hugging Face.

Main information used includes:

- account status
- credit type
- credit amount
- outstanding debt
- credit limit
- expected and actual end dates
- account age
- missing-value indicators
- derived utilization and closure features

`SK_ID_CURR` and `SK_ID_BUREAU` are used only for traceability and are not treated as predictive customer characteristics.

## Workflow

1. Download and load bureau data
2. Inspect data types, missing values and category distributions
3. Remove duplicate rows
4. Remove two very high-missingness fields for this focused prototype
5. Preserve meaningful missingness through indicator features
6. Create financial and date-based features
7. Create a transparent `review_required` prototype label
8. Remove direct label-rule fields from model inputs to reduce circular learning
9. Create stratified train, validation and test sets
10. Build preprocessing pipelines
11. Compare Logistic Regression, Random Forest and XGBoost
12. Tune XGBoost with randomized search
13. Select a probability threshold on validation data
14. Evaluate once on the untouched test set
15. Analyze false positives and false negatives
16. Inspect feature importance and SHAP explanations
17. Produce an advisor-friendly review output
18. Save the trained model and evaluation files

## Target Definition

The public dataset does not provide a verified label indicating that a bureau record contains a genuine reporting error.

For this reason, `review_required` is a transparent **triage label** created for the proof of concept. It combines multiple signals such as meaningful overdue behavior, high debt relative to credit, stale updates, repeated prolongation, and status/date inconsistencies.

A positive label means:

> This record should be prioritized for manual review.

It does **not** mean:

> This record is definitely incorrect.

A production version should use historical records that have been reviewed and labelled by qualified credit advisors.

## Model Evaluation

The notebook reports:

- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Training time
- Prediction time
- False-positive analysis
- False-negative analysis

Accuracy is not used as the main selection metric because review-priority data can be imbalanced. Recall is important because missing a record that needs review can be costly, while precision is important because excessive false alerts would slow the advisor down.

The final numbers should be copied from the executed notebook after training. No performance result is claimed before the notebook is run.

## Explainability

The project uses model feature importance and an optional SHAP analysis. These tools help show which transformed fields influence model predictions and make it easier to inspect unexpected behavior.

## Advisor Output

The final output contains:

- customer ID
- bureau record ID
- review recommendation
- review probability
- important readable signals
- a clear statement that the final decision belongs to the credit advisor

## Privacy and Security Considerations

Credit reports contain sensitive financial and personal information. A production system should include:

- data minimization
- masking or tokenization of personal identifiers
- encryption in transit and at rest
- role-based access control
- audit logs
- secure retention and deletion rules
- restricted use of customer reports for model training
- controlled model and dataset access
- human review before any action is taken

Only information required for the review task should be processed.

## What the AI Should Not Do

The system should not:

- declare a credit-report entry incorrect without verification
- modify a customer's credit report
- approve or reject a loan
- guarantee a credit score change
- replace a qualified credit advisor

The intended role is decision support and prioritization.

## Files Produced by the Notebook

After successful execution, the notebook saves:

- `credit_review_model.pkl`
- `decision_threshold.pkl`
- `model_comparison.csv`
- `threshold_comparison.csv`
- `feature_importance.csv`
- `final_test_metrics.csv`

## Running in Google Colab

1. Upload/open the notebook in Google Colab.
2. Use a standard Python runtime.
3. Run cells from top to bottom.
4. The notebook downloads `bureau.csv` directly.
5. XGBoost and SHAP are installed only if they are missing.
6. Model training uses a stratified sample of up to 300,000 records to keep runtime practical.
7. Download the saved model and CSV outputs after the final cell.

## Libraries

- pandas
- numpy
- matplotlib
- scikit-learn
- xgboost
- shap
- joblib

## Short Task Response

AI can help a credit advisor read a customer's credit report faster by organizing the report into a consistent structure and highlighting the records that deserve attention first. Instead of asking the advisor to manually scan every account, the system can extract useful fields such as account status, credit type, outstanding debt, overdue information, credit limit, account dates and the date of the latest update. It can then create understandable indicators such as credit age, utilization, missing information and unusual combinations of account status and dates.

The AI should work as a prioritization and decision-support tool rather than as the final authority. It can assign a review-priority score to each record and show the main signals behind that score. A high-priority result should mean that the advisor should inspect the entry more closely; it should not mean that the system has confirmed an error. The advisor should still compare the flagged information with the original report and supporting records before deciding whether any correction or further action is required.

To build and validate such a system, historical credit-report records and outcomes from expert review would be the most useful data. The model should be tested on records that were not used during training. I would measure precision, recall, F1-score and the confusion matrix rather than relying only on accuracy. False negatives deserve particular attention because a missed review-worthy record may remain unnoticed. Low-confidence cases should be sent directly to a human advisor, and model predictions should include the relevant evidence instead of returning only a score.

Privacy is a major requirement because credit reports contain sensitive personal and financial information. The system should process only the data required for the task, mask unnecessary identifiers, encrypt data in transit and at rest, restrict access by role, maintain audit logs, and follow clear retention and deletion rules. Customer reports should not automatically be reused for model training. In practice, the safest design is one where AI reduces the time spent finding important information while the credit advisor remains responsible for the final decision.
