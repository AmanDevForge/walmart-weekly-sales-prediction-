# Walmart Weekly Sales Prediction

### One-Week-Ahead Machine Learning Regression Project


**Author:** AmanDevForge  
**Project type:** Supervised machine learning — regression  
**Target:** `Weekly_Sales`  
**Forecast horizon:** One week ahead  
**Project status:** Completed notebook and saved model

---

## Project Overview

This project develops and evaluates a machine learning approach for predicting the next week's sales for each Walmart store using historical weekly sales data. The notebook follows a practical workflow covering data validation, exploratory analysis, feature engineering, chronological model validation, model comparison, holdout evaluation, error analysis, and model saving.

The forecasting setup is a **rolling one-week-ahead prediction**. It assumes that the most recent completed week's actual sales are available before predicting the following week. It is not a single forecast made months in advance.

## Objective

The project aims to determine whether a machine learning regression model can improve on simple forecasting rules when predicting weekly sales at store level. The selected model is compared with previous-week and same-week-last-year baselines, as well as other reference baselines.

## Dataset

The notebook uses `Walmart_Sales.csv`.

- **Rows:** 6,435
- **Columns:** 8
- **Stores:** 45
- **Distinct weekly dates:** 143
- **Date range:** February 5, 2010 – October 26, 2012

The source file contains `Store`, `Date`, `Weekly_Sales`, `Holiday_Flag`, `Temperature`, `Fuel_Price`, `CPI`, and `Unemployment`.

The notebook checks the weekly date sequence and data quality before modelling. The recorded checks found no missing values, duplicate rows, duplicate store-date pairs, or non-positive sales values.

**Prediction-time feature choice:** Although temperature, fuel price, CPI, and unemployment are present in the CSV, they are not used as predictors. The notebook focuses on store, holiday, calendar-cycle, and historical-sales information that is assumed to be available for the one-week-ahead prediction. Sales values are shown without a currency symbol because the dataset does not specify a currency.

## Feature Engineering

The target is `Weekly_Sales`. The model features are:

- Store identifier, one-hot encoded during preprocessing
- `Holiday_Flag`
- Cyclical month and week features (`Month_sin`, `Month_cos`, `Week_sin`, `Week_cos`)
- Previous-sales lags: 1, 2, 4, and 52 weeks
- Four-week rolling average of previous sales (`Sales_Rolling_Mean_4`)

The lag and rolling features are created from prior observations for each store. Rows without the minimum history needed for the four-week lag and rolling average are removed. The resulting modelling dataset contains 6,255 rows.

## Workflow and Validation

1. Load the CSV, parse dates, sort by store and week, and validate weekly continuity.
2. Inspect the data and visualise sales distributions, store differences, and weekly patterns.
3. Create calendar and historical-sales features using prior observations.
4. Split the observations chronologically into a training period and a later holdout period.
5. Compare feature sets and evaluate candidate models using four chronological validation folds, each covering 13 weeks.
6. Select the best-performing machine learning candidate by mean validation RMSE.
7. Evaluate the selected model and baselines on the later holdout period.
8. Examine seasonal behaviour, holiday performance, store-level errors, residuals, and permutation feature importance.
9. Save the model artifact and verify that it reproduces predictions for the first holdout week.

**Training period:** March 5, 2010 – April 13, 2012 (4,995 rows)  
**Holdout period:** April 20, 2012 – October 26, 2012 (1,260 rows)

Preprocessing is placed inside scikit-learn pipelines. Store is one-hot encoded; numeric features are median-imputed, and scaling is applied where appropriate. This keeps preprocessing fitted within each training fold.

## Models Compared

The notebook compares six regression algorithms:

- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- K-Nearest Neighbours (KNN) Regressor
- Linear Support Vector Regression (Linear SVR)

It also evaluates simple baselines: the training mean, store mean, previous week's sales, and the same week's sales from the prior year.

The **Random Forest Regressor** was selected as the strongest machine learning candidate by mean validation RMSE. One important qualification is that the same-week-last-year baseline had a slightly lower mean validation RMSE (90,725) than Random Forest (91,221). Random Forest therefore did not beat that seasonal baseline on average across validation, even though it performed better in three of the four validation folds.

## Holdout Results

The later holdout results are summarised below. Lower MAE, RMSE, and WAPE are better; higher R² is better.

| Method | RMSE | WAPE |
|---|---:|---:|
| **Random Forest** | **61,486.46** | **3.830%** |
| Previous-week baseline | 75,599.30 | 4.889% |
| Same-week-last-year baseline | 83,685.99 | 5.322% |

Random Forest's holdout **MAE was 39,748.10** and **R² was 0.987**. On this holdout period, Random Forest had lower RMSE and WAPE than both comparison baselines. The weekly bootstrap comparison also produced 95% intervals below zero for the difference between Random Forest RMSE and each baseline RMSE, favouring Random Forest on this holdout.

The model also had lower RMSE than the previous-week baseline in 38 of 45 stores and lower RMSE than the same-week-last-year baseline in 37 of 45 stores.

## Model Interpretation

Permutation feature importance on the holdout indicated that the previous week's sales (`Sales_Lag_1`) and the four-week rolling mean were the most influential features, followed by the 52-week sales lag. This measures how much prediction error increases when a feature is shuffled; it does not establish that a feature causes sales to change.

## Saved Model

The notebook saves `walmart_weekly_sales_model.joblib`. The artifact contains the fitted model, model name, feature-column list, store information, training period, holdout metrics, and recorded software versions. The notebook reloads the saved artifact and checks that its predictions match the original predictions for the first holdout week.

## Project Files

The project folder contains the following files:

- `Walmart_Weekly_Sales_Regression.ipynb` — project notebook and analysis.
- `Walmart_Sales.csv` — dataset used by the notebook.
- `walmart_weekly_sales_model.joblib` — saved model artifact.
- `README.md` — project documentation.

## How to Run

1. Download or clone the project repository.
2. Keep `Walmart_Sales.csv` in the same folder as the notebook when running locally.
3. Create and activate a Python environment.
4. Install the required libraries: `pip install joblib matplotlib numpy pandas scikit-learn ipykernel`.
5. Open `Walmart_Weekly_Sales_Regression.ipynb` in Jupyter Notebook or Visual Studio Code and run the cells in order.

The notebook also supports Google Colab. When using Colab with Google Drive, update `GOOGLE_DRIVE_CSV_PATH` in the notebook so it points to the location of the CSV in Drive.

## Limitations and Future Work

- The forecast is one week ahead and assumes the latest actual weekly sales are available.
- The dataset ends on October 26, 2012 and covers fewer than three years, including only two Christmas seasons.
- The holdout period excludes November and December and was examined during project development. It is a useful later-period check, not an untouched final test of year-round performance.
- The same-week-last-year baseline slightly outperformed Random Forest on average validation RMSE. In the November–December validation subset, the seasonal baseline also had lower WAPE than the model.
- Holiday validation results are based on a small number of weeks and should be interpreted cautiously.
- Promotions, inventory, and other operational information are not included.

Possible next steps include evaluating on genuinely new weeks, especially November and December, and exploring additional holiday-timing, promotion, and inventory features where reliable data is available.

## Author

**AmanDevForge**  
Aspiring AI Engineer | Machine Learning | Generative AI

This project was developed as part of a practical machine learning learning journey. Results describe the supplied dataset and the evaluation design in this notebook; they should not be interpreted as guaranteed future forecasting accuracy.
