import requests
import json

# Define the URL of your API endpoint
# Use a clean URL string without any markdown formatting
url = 'http://127.0.0.1:5000/predict_yield'

# Define the new data for the prediction
# This data must be in the same format as the JSON the API expects
data = {
    "Area harvested": 120000,
    "Production": 90000,
    "Year": 2026,
    "JUN": 50,
    "JUL": 80,
    "AUG": 70,
    "SEP": 60,
    "Item": "Rice"
}

# Send the POST request
response = requests.post(url, json=data)

# Print the result
if response.status_code == 200:
    prediction = response.json()
    print("Prediction successful!")
    print(f"Predicted Yield: {prediction['predicted_yield']:.2f} kg/ha")
else:
    print("An error occurred:")
    print(response.json())
