# Freight Rate Prediction — 5-Minute Video Script

## 1. Introduction — 30 seconds

Hi, I’m Viral Sherathiya.

In this assessment, my objective was to predict the **posted freight rate** for a load based on historical freight data.

The main approach I followed was a supervised machine learning regression pipeline using **LightGBM**.

The dataset contains historical load information such as distance, weight, pickup and delivery locations, equipment type, market conditions, quote signals, and date information.

My focus was to build a model that performs well on unseen future data while keeping the solution simple, reproducible, and practical.

---

## 2. Approach — 1 minute

I started by loading the training and validation datasets and performing basic preprocessing.

The date column was converted into a proper datetime format.

For weight, I converted negative values to their absolute values and handled missing values using the median.

I also applied median imputation to missing market index values.

For validation, I did not use a completely random train-test split.

Instead, I used a **time-based holdout**.

I trained the initial model using data before September 2025, and used September and October 2025 as the holdout period.

This is important for this problem because freight rates are time-dependent, and a random split could allow information from future periods to influence the training data.

After evaluating the model on the holdout period, I retrained the final model using the complete training dataset and used the selected number of boosting rounds.

Finally, I generated predictions for the November and December validation data.

---

## 3. Model and Feature Engineering — 1 minute 30 seconds

For the model, I used **LightGBM regression**.

I selected LightGBM because it works well with structured and tabular datasets, can capture nonlinear relationships, and is computationally efficient for a dataset of this size.

For feature engineering, I created several groups of features.

First, I created date-based features:

* Month
* Day of week
* Day of month
* Week of year
* Quarter
* Weekend indicator

These features allow the model to capture seasonal and weekly pricing patterns.

Next, I created transformed numerical features.

For distance and weight, I used logarithmic transformations:

`log_distance` and `log_weight`.

These help reduce the effect of very large values and allow the model to capture relationships that may not be purely linear.

I also created interaction features.

For example:

`distance × weight`

and

`distance × quote_signal`.

These are useful because freight pricing is not determined by distance alone. A long-distance load with a heavier weight can have a very different rate from a lighter load over the same distance.

For categorical variables such as pickup location, delivery location, and equipment type, I used label encoding.

The same encoders fitted on the training data were reused for validation and December prediction data, with unseen categories mapped to `-1`.

The model used parameters such as a learning rate of 0.05 and 127 leaves, with feature and bagging fractions to help control overfitting.

I also used early stopping during the holdout evaluation.

---

## 4. Validation Results — 1 minute

For evaluation, I used three metrics:

**RMSE, MAE, and MAPE.**

RMSE measures the overall prediction error while giving more weight to larger errors.

MAE gives the average absolute difference between the actual and predicted freight rate.

MAPE provides the error as a percentage.

The September–October holdout was particularly important because these dates were not used for training the initial model.

The resulting metrics from my run were:

**RMSE: $[INSERT YOUR RMSE]**

**MAE: $[INSERT YOUR MAE]**

**MAPE: [INSERT YOUR MAPE]%**

The model also provided feature importance based on gain.

The strongest features were primarily related to the load characteristics, market conditions, distance, quote signal, and location information.

After validation, I used the best boosting iteration from the holdout model and retrained the final model on all available training data.

---

## 5. December Predictions — 45 seconds

For the December prediction task, I loaded the December chart input data.

The December input did not contain the complete market information required by the model, so I derived daily average `market_index` and `quote_signal` values from the available December validation loads.

I then filled any remaining missing values using the median.

For the requested route, I used the specified Lexington and Fort Wayne coordinates.

After applying the same feature-engineering pipeline, I generated the December predictions using the final LightGBM model.

I also clipped predictions to a minimum of 50 dollars to avoid unrealistic extremely low predicted rates.

Finally, I generated a daily December chart showing the average predicted freight rate along with the daily minimum and maximum prediction range.

---

## 6. Final Solution Summary — 30 seconds

So, overall, my submitted solution follows a straightforward machine learning pipeline:

**Data preprocessing → Feature engineering → Time-based validation → LightGBM regression → Full-data retraining → Validation predictions → December predictions and visualization.**

The main goal was not to overcomplicate the solution, but to create a model that is practical, reproducible, and aligned with the temporal nature of freight-rate prediction.

The final outputs include the validation prediction CSV, December prediction CSV, and the December freight-rate chart.

Thank you.
