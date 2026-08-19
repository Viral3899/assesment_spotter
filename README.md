# Freight Rate Prediction Challenge

Please refer to `Freight_Rate_ML_Assessment.pdf` for the complete assessment instructions and requirements.

## Tasks

1. **Train and validate the model**

   * Use `data/train_test.csv` for model training and validation.
   * Clearly document your data split and validation approach.

2. **Generate validation predictions**

   * Predict the `posted_rate` for every load in `data/validation.csv`.
   * Each load is uniquely identified by `load_id`.
   * Use `data/validation_predictions_template.csv` as the required output format.
   * Fill the `predicted_rate` column with the corresponding predictions.
   * Save the completed file as:
     `validation_predictions.csv`

3. **Generate December predictions**

   * Predict the freight rate for every row in:
     `data/december_chart_inputs.csv`
   * Fill the `predicted_rate` column with your model's predictions.
   * Preserve the existing columns and file structure.

4. **Run the scorer**

   Install the required dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

   Then run:

   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
   ```

   The scorer will validate both prediction files and generate:

   ```text
   scorer_results/candidate_december.png
   ```

## Submission Requirements

Submit the following:

### 1. GitHub Repository

The repository should contain:

* Source code
* `requirements.txt`
* README with setup and run instructions
* Any necessary configuration or supporting files

### 2. Validation Predictions

```text
validation_predictions.csv
```

This file must contain predictions for every `load_id` in `data/validation.csv`.

### 3. Report

Submit a **PDF or DOCX report** containing:

* Problem overview
* Data preprocessing
* Feature engineering
* Model selection
* Training methodology
* Data split and validation approach
* Validation metrics
* Model performance analysis
* Key findings
* `candidate_december.png`

### 4. Loom Video

Provide a **2–3 minute Loom video** covering:

* Your approach
* Model and feature engineering
* Validation results
* December predictions
* Brief explanation of the submitted solution

## Final Submission Checklist

* [ ] GitHub repository submitted
* [ ] `requirements.txt` included
* [ ] README/run instructions included
* [ ] `validation_predictions.csv` generated
* [ ] December predictions generated
* [ ] Scorer runs successfully
* [ ] `scorer_results/candidate_december.png` included in the report
* [ ] PDF/DOCX report completed
* [ ] 2–3 minute Loom video link provided
