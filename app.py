from flask import Flask, render_template, request
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = pickle.load(open('model/model.pkl', 'rb'))

# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        input_values = request.form.values()

        # Convert into float list
        features = [float(x) for x in input_values]

        # Convert into numpy array
        final_input = np.array([features])

        # Predict
        prediction = model.predict(final_input)

        # Show result
        return render_template('index.html',
                               prediction_text=f"Predicted Disease: {prediction[0]}")

    except Exception as e:
        return render_template('index.html',
                               prediction_text=f"Error: {str(e)}")


# Run server
if __name__ == "__main__":
    app.run(debug=True)