from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import os

app = Flask(__name__, static_folder='.')

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'heart_disease_pipeline.pkl')
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run training to create `heart_disease_pipeline.pkl`.")

model = joblib.load(MODEL_PATH)


@app.route('/')
def index():
    return send_from_directory('.', 'App.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON with either:
      - { "features": [f1, f2, ...] }
    or
      - { "feature_string": "f1,f2,f3,..." }

    Returns JSON: { prediction: "Heart Disease"|"No Heart Disease", probability: float }
    """
    data = request.get_json(force=True)
    if data is None:
        return jsonify({'error': 'No JSON body provided'}), 400

    if 'features' in data:
        features = data['features']
    elif 'feature_string' in data:
        try:
            features = [float(x.strip()) for x in data['feature_string'].split(',') if x.strip() != '']
        except Exception as e:
            return jsonify({'error': f'Could not parse feature_string: {e}'}), 400
    else:
        return jsonify({'error': 'Provide "features" array or "feature_string".'}), 400

    try:
        arr = np.array(features, dtype=float).reshape(1, -1)
    except Exception as e:
        return jsonify({'error': f'Invalid features array: {e}'}), 400

    try:
        pred = model.predict(arr)[0]
        proba = None
        if hasattr(model, 'predict_proba'):
            proba = float(model.predict_proba(arr)[0][1])

        label = 'Heart Disease' if int(pred) == 1 else 'No Heart Disease'
        return jsonify({'prediction': label, 'probability': proba})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {e}'}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
