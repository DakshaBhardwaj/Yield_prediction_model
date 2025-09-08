# Agricultural Yield Prediction Model

A machine learning model that predicts agricultural crop yields based on historical data, rainfall patterns, and various agricultural parameters. The model uses Random Forest regression and includes a Flask API for making predictions.

## 📊 Project Overview

This project combines FAO (Food and Agriculture Organization) agricultural data with rainfall data to create a predictive model for crop yields. The model considers factors such as:

- **Area harvested** (hectares)
- **Production** (tons)
- **Year** of cultivation
- **Rainfall data** for key months (June, July, August, September)
- **Crop type** (encoded)

## 🚀 Features

- **High Accuracy**: R² score of 0.99 and MAE of 319.69
- **Multiple Crop Support**: Works with various crop types from the FAO dataset
- **Rainfall Integration**: Incorporates seasonal rainfall patterns for better predictions
- **REST API**: Easy-to-use Flask API for making predictions
- **Model Persistence**: Trained models are saved and can be loaded for inference

## 📁 Project Structure

```
Yield _predict_model/
├── app.py                              # Flask API server
├── test_api.py                         # API testing script
├── yield_year.ipynb                    # Main Jupyter notebook with model training
├── best_model_with_rainfall.joblib     # Trained Random Forest model
├── best_model.joblib                   # Alternative trained model
├── label_encoder.joblib                # Label encoder for crop types
├── FAOSTAT_data_en_7-4-2025.csv       # FAO agricultural dataset
├── rain-agriculture.csv                # Rainfall dataset
└── *.png                              # Visualization plots
```

## 🛠️ Installation & Setup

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

## 🎯 Usage

### Training the Model

1. **Run the Jupyter notebook**
   ```bash
   jupyter notebook yield_year.ipynb
   ```

2. **Execute all cells** to train the model and generate visualizations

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

#### Via API (Recommended)

Send a POST request to `http://127.0.0.1:5000/predict_yield` with the following JSON structure:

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

#### Supported Crop Types

The model supports all crop types from the FAO dataset, including:
- Rice, Wheat, Maize, Barley
- Various pulses (Chickpea, Pigeonpea, etc.)
- Oilseeds (Groundnut, Sesamum, etc.)
- Fruits and Vegetables
- And many more...

## 📈 Model Performance

- **R² Score**: 0.99 (99% variance explained)
- **Mean Absolute Error**: 319.69 kg/ha
- **Algorithm**: Random Forest Regressor
- **Cross-validation**: 3-fold CV used for hyperparameter tuning

## 🔧 Model Features

### Input Features
1. **Area harvested** - Total area under cultivation (hectares)
2. **Production** - Total production (tons)
3. **Year** - Year of cultivation
4. **JUN** - June rainfall (mm)
5. **JUL** - July rainfall (mm)
6. **AUG** - August rainfall (mm)
7. **SEP** - September rainfall (mm)
8. **Item** - Crop type (encoded)

### Data Sources
- **FAO Dataset**: Contains agricultural production data for India from 1961-2025
- **Rainfall Dataset**: Contains monthly rainfall data for different states

## 📊 Visualizations

The project includes several visualization plots:
- `actual_vs_predicted.png` - Actual vs Predicted yield comparison
- `cv_scores.png` - Cross-validation scores
- `feature_importance.png` - Feature importance analysis
- `residuals_plot.png` - Residual analysis

## 🔍 Data Preprocessing

1. **Data Merging**: FAO data is merged with rainfall data on year
2. **Missing Value Handling**: IterativeImputer used for numeric columns
3. **Categorical Encoding**: LabelEncoder for crop types
4. **Feature Selection**: 8 key features selected for training

## 🚨 Error Handling

The API includes comprehensive error handling:
- Invalid crop types return appropriate error messages
- Missing model files are detected and reported
- Input validation ensures data integrity

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request


## 📞 Support

For questions or issues, please open an issue in the repository or contact the maintainer.

---

**Note**: This model is trained on Indian agricultural data and may not be directly applicable to other regions without retraining.
