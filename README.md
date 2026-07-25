# Agricultural Yield Prediction Model

A machine learning model that predicts agricultural crop yields based on historical data, rainfall
patterns, and various agricultural parameters. The model uses Random Forest regression and includes a
Flask API for making predictions.

This README documents a **target leakage audit** carried out on the original model, the corrected
results, and the parts of the pipeline that are still pending retraining. Reported metrics are
reproducible via `leakage_check.py`.

## Project Overview

This project combines FAO (Food and Agriculture Organization) agricultural data with rainfall data to
create a predictive model for crop yields. The model considers factors such as:

- **Area harvested** (hectares)
- **Year** of cultivation
- **Rainfall data** for key months (June, July, August, September)
- **Crop type** (encoded)

`Production` (tons) was part of the original feature set and has been removed from the corrected
model. See the audit section below for why.

## ⚠️ Target Leakage Audit

**The problem.** The original model reported an R² of 0.99 with an MAE of 319.69 kg/ha. An
independent rerun using one-hot encoding produced an even more extreme R² of 1.0000 with an MAE of
0.47 kg/ha. Both are symptoms of the same defect: the feature set contained both `Production` and
`Area harvested` while the prediction target was `Yield`, and these three quantities are related by
definition.

```
Yield ≈ Production ÷ Area harvested
```

Measured directly on the merged dataset, the Pearson correlation between `Production / Area harvested`
and `Yield` is **r = 1.0000**. The model was not learning a relationship between rainfall and yield —
it was performing division. Feature importances confirmed this: `Production` and `Area harvested`
carried the weight while the rainfall variables contributed almost nothing.

This also made the API unusable in its intended setting. Predicting yield requires the user to supply
production, but anyone who already knows the production figure does not need a yield prediction.

**The fix.** `Production` was removed from the feature set, leaving only inputs genuinely available
before harvest: planting area, crop type, year, and seasonal rainfall. Tree depth was then constrained
(`max_depth=12`, `min_samples_split=5`), because without the arithmetic shortcut the unconstrained
forest attempted to memorize noise across crops differing by orders of magnitude in yield.

## Features

- **Honest, audited accuracy**: R² of 0.8925 after leakage removal
- **Reproducible metrics**: every figure verifiable via `leakage_check.py`
- **Multiple Crop Support**: Works with various crop types from the FAO dataset
- **Rainfall Integration**: Incorporates seasonal rainfall patterns
- **REST API**: Flask API for making predictions
- **Model Persistence**: Trained models are saved and can be loaded for inference

## Project Structure

```
Yield _predict_model/
├── app.py                              # Flask API server
├── test_api.py                         # API testing script
├── leakage_check.py                    # Leakage audit — reproduces all reported metrics
├── yield_year.ipynb                    # Main Jupyter notebook with model training
├── best_model_with_rainfall.joblib     # Trained Random Forest model (pre-audit, leaky)
├── best_model.joblib                   # Alternative trained model
├── label_encoder.joblib                # Label encoder for crop types
├── FAOSTAT_data_en_7-4-2025.csv        # FAO agricultural dataset
├── rain-agriculture.csv                # Rainfall dataset
└── *.png                               # Visualization plots (pre-audit, see note)
```

## Installation & Setup

### Prerequisites
- Python 3.7+
- pip (Python package installer)

### Setup Instructions

1. **Clone or download the project**
   ```bash
   cd "Yield _predict_model"
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv my_venv

   # On Windows
   my_venv\Scripts\activate

   # On macOS/Linux
   source my_venv/bin/activate
   ```

3. **Install required packages**
   ```bash
   pip install pandas numpy scikit-learn flask joblib matplotlib seaborn requests
   ```

## Usage

### Verifying the Audit

Before training or serving, the leakage findings can be reproduced directly:

```bash
python leakage_check.py
```

This trains the leaky and corrected configurations on the same split and prints the leakage
correlation, both sets of metrics, and ranked feature importances for each. Runtime is under a minute.
Results are seed-dependent; the script fixes `random_state=42`.

### Training the Model

1. **Run the Jupyter notebook**
   ```bash
   jupyter notebook yield_year.ipynb
   ```

2. **Execute all cells** to train the model and generate visualizations

Note that the notebook currently reproduces the original leaky configuration. Removing `'Production'`
from the `features` list and adding the depth constraints is required to train the corrected model.

### Using the API

1. **Start the Flask server**
   ```bash
   python app.py
   ```
   The API will be available at `http://127.0.0.1:5000`

2. **Test the API**
   ```bash
   python test_api.py
   ```

### Making Predictions

Send a POST request to `http://127.0.0.1:5000/predict_yield`:

```json
{
    "Area harvested": 120000,
    "Production": 90000,
    "Year": 2026,
    "JUN": 50,
    "JUL": 80,
    "AUG": 70,
    "SEP": 60,
    "Item": "Rice"
}
```

**Response:**
```json
{
    "predicted_yield": 1234.56
}
```

> **Known limitation.** The endpoint above still expects `Production` and is served by the pre-audit
> model artifact (`best_model_with_rainfall.joblib`). Its predictions therefore reflect the leaky
> configuration, not the 0.8925 R² reported below. Retraining without `Production` and dropping that
> field from the request schema is the top item under Future Work.

#### Supported Crop Types

The model supports all crop types from the FAO dataset, including:
- Rice, Wheat, Maize, Barley
- Various pulses (Chickpea, Pigeonpea, etc.)
- Oilseeds (Groundnut, Sesamum, etc.)
- Fruits and Vegetables
- And many more...

## Model Performance

Random Forest Regressor, 80/20 train-test split, `random_state=42`.

| Metric | Pre-audit (leaky) | Corrected |
| :--- | :--- | :--- |
| **R² Score** | 0.99 reported / 1.0000 on rerun *(invalid)* | **0.8925** |
| **MAE** | 319.69 reported / 0.47 on rerun *(invalid)* | **2,048.19 kg/ha** |
| **Input features** | 8 (incl. `Production`) | 7 (`Production` removed) |

The two pre-audit figures differ because the notebook uses `LabelEncoder` with `IterativeImputer`
while the audit script uses one-hot encoding with row-wise dropping. Both configurations exhibit the
same leakage; the encoding choice only affects how completely the model exploits it.

**On the MAE.** 2,048 kg/ha is large in absolute terms, but the dataset spans crops whose yields differ
by more than an order of magnitude — cereals sit near ~3,000 kg/ha while sugarcane routinely exceeds
70,000 kg/ha. The error is dominated by the high-magnitude crops. Per-crop or log-transformed
evaluation would give a fairer picture and is listed under Future Work.

**Cross-validation.** The original notebook used 3-fold CV during hyperparameter tuning, returning a
mean R² of 0.9206 for the leaky configuration. **No cross-validation has yet been run on the corrected
model**, so the 0.8925 figure rests on a single split and should be treated as provisional until
confirmed.

### Feature Importances (corrected model)

| Rank | Feature | Importance |
| :--- | :--- | :--- |
| 1 | Sugar cane (crop indicator) | 50.4% |
| 2 | Area harvested | 6.8% |
| 3 | Bananas (crop indicator) | 6.4% |
| 4 | Year | 5.7% |
| 5 | Papayas (crop indicator) | 5.1% |

Crop identity dominates. Roughly half the predictive power comes from knowing whether the row is
sugarcane, whose yield magnitude sits so far outside the rest of the distribution that the variable
functions as a scale switch. `Year` captures multi-decade agronomic improvement and `Area harvested`
captures scale effects.

The monsoon rainfall features (`JUN`, `JUL`, `AUG`, `SEP`) do **not** appear in the top five, and their
individual contributions are small. This is a genuine finding rather than a defect: at this level of
aggregation, between-crop variation swamps year-to-year rainfall variation. Isolating a rainfall signal
would require modelling within a single crop.

## Model Features

### Input Features (corrected model)
1. **Area harvested** - Total area under cultivation (hectares)
2. **Year** - Year of cultivation
3. **JUN** - June rainfall (mm)
4. **JUL** - July rainfall (mm)
5. **AUG** - August rainfall (mm)
6. **SEP** - September rainfall (mm)
7. **Item** - Crop type (encoded)

`Production` was the eighth feature in the original model and has been removed.

### Data Sources
- **FAO Dataset**: Agricultural production data for India, 1961–2025
- **Rainfall Dataset**: Monthly rainfall data for different states

## Visualizations

The repository contains the following plots:
- `actual_vs_predicted.png` - Actual vs Predicted yield comparison
- `cv_scores.png` - Cross-validation scores
- `feature_importance.png` - Feature importance analysis
- `residuals_plot.png` - Residual analysis

> **Note.** These were generated from the pre-audit model. `actual_vs_predicted.png` shows a
> near-perfect diagonal and `feature_importance.png` shows `Production` dominating — both artifacts of
> the leakage described above, not of genuine model quality. They are retained as a record of the
> original state and need regenerating from the corrected model.

## Data Preprocessing

1. **Data Merging**: FAO data merged with rainfall data on year
2. **Missing Value Handling**: IterativeImputer for numeric columns (notebook); row-wise dropping in
   `leakage_check.py`
3. **Categorical Encoding**: LabelEncoder for crop types (notebook); one-hot in `leakage_check.py`
4. **Feature Selection**: 7 features after leakage removal, down from 8
5. **Regularization**: `max_depth=12`, `min_samples_split=5` on the corrected model to prevent
   overfitting across high-variance yield distributions

## Error Handling

The API includes error handling for:
- Invalid crop types, which return appropriate error messages
- Missing model files, which are detected and reported
- Input validation to ensure data integrity

## Future Work

**Closing out the audit**
- Retrain and re-save the model artifact without `Production`, and remove that field from the
  `/predict_yield` request schema so the served model matches the corrected one
- Regenerate all four visualization plots from the corrected model
- Run k-fold cross-validation on the corrected model to confirm the 0.8925 R² is stable across splits
  rather than an artifact of one partition

**Modelling**
- Report R² and MAE per crop, so aggregate metrics are not dominated by sugarcane
- Apply a log transform to the target, or route crops through separate cluster-level models, to reduce
  error variance across classes differing by an order of magnitude
- Fit within a single crop to test whether monsoon variables carry real predictive weight once
  between-crop variance is removed
- Replace manually chosen depth and split thresholds with a Bayesian or grid hyperparameter search

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

---

**Note**: This model is trained on Indian agricultural data and may not be directly applicable to other
regions without retraining.
