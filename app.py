import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Create a Flask web server instance
app = Flask(__name__)

# Load the trained model and label encoder
try:
    model = joblib.load('best_model_with_rainfall.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
    print("Model and LabelEncoder loaded successfully.")
except FileNotFoundError:
    print("Error: Model files not found. Please ensure they are in the same directory.")
    exit()

# Define the API endpoint for making predictions
@app.route('/predict_yield', methods=['POST'])
def predict_yield():
    # Get the JSON data from the request body
    data = request.get_json(force=True)

    # Convert the input data to a DataFrame
    input_df = pd.DataFrame([data])

    # Transform the 'Item' using the loaded LabelEncoder
    try:
        input_df['Item_Encoded'] = label_encoder.transform(input_df['Item'])
    except ValueError as e:
        return jsonify({"error": f"Invalid crop type. {e}"}), 400

    # Ensure the features are in the correct order for the model
    features = ['Area harvested', 'Production', 'Year', 'JUN', 'JUL', 'AUG', 'SEP', 'Item_Encoded']

    # Make a prediction
    prediction = model.predict(input_df[features])

    # Return the prediction as a JSON response
    return jsonify(predicted_yield=prediction[0])

# Start the Flask development server
if __name__ == '__main__':
    # 'debug=True' is for development, set to 'False' in production
    app.run(port=5000, debug=True)
