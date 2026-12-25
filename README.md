# Cardiovascular Risk Prediction Using Machine Learning

MSc Business Analytics research project.

This project compares five machine learning models for identifying people with heart disease from health survey data, then uses SHAP to explain which factors drive the predictions.

## At a glance

- **Data:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2023, a US health survey
- **Sample:** 411,899 respondents after cleaning, with 27 variables selected from about 350
- **Target:** whether a respondent has ever been diagnosed with coronary heart disease or a heart attack (about 8.4% of respondents)
- **Best model by ROC-AUC:** LightGBM, at 0.838

## Method

The project follows the CRISP-DM framework:

1. **Prepare the data:** select variables, handle missing values (mode and KNN imputation), remove outliers, and encode and scale features
2. **Split the data:** 80% training and 20% testing, stratified by outcome
3. **Balance the classes:** apply SMOTE to the training data only
4. **Train and tune:** randomised search with stratified 5-fold cross-validation for the tuned models
5. **Evaluate:** use ROC-AUC as the main metric, alongside precision, recall and F1-score
6. **Explain:** apply SHAP to the LightGBM model

## Results

Precision, recall and F1-score are for the heart disease class, at the default threshold.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.75 | 0.21 | **0.74** | 0.33 | 0.822 |
| Random Forest | 0.91 | 0.39 | 0.18 | 0.25 | 0.828 |
| XGBoost | 0.91 | 0.47 | 0.14 | 0.21 | 0.833 |
| **LightGBM** | 0.91 | **0.48** | 0.13 | 0.21 | **0.838** |
| Neural Network | 0.82 | 0.26 | 0.61 | **0.37** | 0.829 |

![ROC curves for the five models](roc-curves.png)

**What this shows**

- LightGBM ranked people by risk best, although all five models were close (0.822 to 0.838).
- At the default threshold, LightGBM found only 13% of heart disease cases. Logistic Regression found 74%, but with many more false alarms.
- Accuracy is misleading here, because most respondents do not have heart disease.

![Accuracy, precision, recall and F1-score by model](model-performance.png)

## What drives the predictions

Age, high blood pressure and general health had the largest influence on the LightGBM model.

![Top predictors ranked by mean absolute SHAP value](shap-top-predictors.png)

## Limitations

- The data is self-reported and comes from a single survey year, so the models identify existing diagnoses rather than forecast future disease.
- Decision thresholds were not tuned, which contributes to the low recall of the tree-based models.
- High blood pressure, cholesterol, smoking and asthma were encoded in reverse (1 = No). This reverses their direction in the SHAP plots in the notebook, but not their importance ranking.
- Alcohol consumption kept its original BRFSS survey codes, so its importance should be interpreted with caution.
- SMOTE was applied before cross-validation, so the tuning scores are optimistic. The results above come from a separate test set.
- SHAP values show associations, not causes.
- The models have not been validated on an independent dataset.

This is a research project and is not a diagnostic tool.

## Tools

Python, Google Colab, scikit-learn, imbalanced-learn, XGBoost, LightGBM, TensorFlow, SHAP

## Files

- [`cardiovascular-risk-prediction_Code.ipynb`](cardiovascular-risk-prediction_Code.ipynb): full code, charts and results
- [`BRFSS_Surveydata_2023.zip`](BRFSS_Surveydata_2023.zip): the prepared dataset (CSV) used in the notebook
- `BRFSS_Codebook_2023`: the CDC's description of each survey variable (download it and open it in a browser)
- [`Column_with_descriptions.zip`](Column_with_descriptions.zip): the selected columns and what they mean

## Data source

Centers for Disease Control and Prevention (CDC), [Behavioral Risk Factor Surveillance System 2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html).

The prepared CSV has 428,738 rows and 27 variables selected from the original file. Variables were renamed, and refused or unknown answers were set to missing. It keeps the original survey codes, so use the codebook to interpret the values. The CDC's [calculated variables guide](https://www.cdc.gov/brfss/annual_data/2023/pdf/2023-calculated-variables-version4-508.pdf) explains the names that start with an underscore.

To run the notebook, change the file path in the `read_csv` cell to where you saved the data.

<details>
<summary>Variable names and their CDC codes</summary>

| Name in this project | CDC variable |
|---|---|
| `General_Health` | `GENHLTH` |
| `Stroke` | `CVDSTRK3` |
| `Skin_cancer` | `CHCSCNC1` |
| `Other_cancer` | `CHCOCNC1` |
| `C.O.P.D/emphysema/chronic_bronchitis` | `CHCCOPD3` |
| `Depression` | `ADDEPEV3` |
| `Kidney` | `CHCKDNY2` |
| `Diabetes` | `DIABETE4` |
| `Diff_walk` | `DIFFWALK` |
| `Alcohol_consumption` | `ALCDAY4` |
| `Race` | `_IMPRACE` |
| `Exercise` | `_TOTINDA` |
| `Heart_Disease` | `_MICHD` |
| `Asthma` | `_LTASTH1` |
| `Arthritis` | `_DRDXAR2` |
| `Sex` | `_SEX` |
| `Age` | `_AGE_G` |
| `Height` | `HTM4` |
| `Weight_kg` | `WTKG3` |
| `BMI` | `_BMI5` |
| `Smoke` | `_RFSMOK3` |
| `Cholesterol` | `_RFCHOL3` |
| `High_BP` | `_RFHYPE6` |
| `Oxygen_intake` | `MAXVO21_` |
| `Mental_health_days` | `_MENT14D` |
| `Physical_health_days` | `_PHYS14D` |
| `Checkup` | `CHECKUP1` |

</details>

## Author

Sumi Mandal

The full report is available on request.
