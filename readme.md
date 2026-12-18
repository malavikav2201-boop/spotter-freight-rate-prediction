Freight Rate Prediction Challenge
Spotter – Machine Learning Engineer Assessment
1. Project Overview

This project develops a Machine Learning solution to predict freight shipping rates using historical shipment data.

The objective is to explore the dataset, perform preprocessing and feature engineering, compare regression models, and generate predictions for validation and December 2025 shipments.

2. Dataset Description

The project uses the following datasets:

data/train_test.csv – 48,000 training records.
data/validation.csv – 12,000 validation records.
data/validation_predictions_template.csv – Prediction output template.
data/december_chart_inputs.csv – 31 December prediction records.

The target variable is posted_rate.

3. Data Preprocessing

The following preprocessing steps were implemented:

Converted dates into year, month, day and weekday features.
Handled missing numerical values using median imputation.
Handled missing categorical values using most-frequent imputation.
Applied One-Hot Encoding to categorical features.
Used handle_unknown="ignore" for unseen categories.

Negative weight values were identified during data exploration and retained pending business clarification.

4. Machine Learning Models

The following regression models were compared:

Random Forest Regressor
Extra Trees Regressor
Model Performance
Model	MAE	RMSE
Random Forest	158.70	661.76
Extra Trees	162.81	690.54

Random Forest was selected because it achieved lower MAE and RMSE on the chronological validation experiment.

5. Validation Strategy

A chronological validation strategy was used:

Training period: January–August 2025.
Validation period: September–October 2025.

This approach simulates predicting future freight rates using historical data.

6. Generated Outputs

The solution generates:

validation_predictions.csv – 12,000 validation predictions.
data/december_chart_inputs.csv – 31 December predictions.
scorer_results/candidate_december.png – December prediction chart.
model_comparison.csv – Model comparison results.
7. Installation

Install the required dependencies:

bash
python -m pip install -r requirements.txt

8. Run the Model

Run:

bash
python model.py

9. Validate the Output

Run:

bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv


Successful verification should report:

12,000 validation predictions validated.
31 December predictions validated.
December prediction chart generated.

Note: The provided scoring script checks output format and generates the chart. It does not calculate predictive accuracy.

10. Project Conclusion

Random Forest achieved better chronological validation performance than Extra Trees and was selected as the preferred model.

The project demonstrates data exploration, preprocessing, feature engineering, model comparison, validation and freight-rate prediction.

11. Submission Deliverables
Source code.
Dependencies.
Instructions to run the project.
Validation prediction CSV.
December prediction chart.
Technical assessment report.
Loom presentation.