from flask import Flask, request, jsonify
from pycaret.classification import load_model
import pandas as pd
import os
import csv
from datetime import datetime

app = Flask(__name__)

LOG_PATH = '/home/user/ml-retraining-ab-pipeline/logs/ab_requests.csv'
MODEL_A_PATH = '/home/user/ml-retraining-ab-pipeline/models/model_A'
MODEL_B_PATH = '/home/user/ml-retraining-ab-pipeline/models/model_B'

model_a = load_model(MODEL_A_PATH)
model_b = load_model(MODEL_B_PATH)

def choose_model(user_id):
    share = float(os.getenv('TRAFFIC_B_SHARE', '0.5'))
    bucket = (user_id * 37) % 100
    if bucket < int(share * 100):
        return 'B', model_b
    return 'A', model_a

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    user_id = int(data['user_id'])
    features = pd.DataFrame([data['features']])
    true_label = data.get('true_label', '')

    version, model = choose_model(user_id)
    prediction = model.predict(features)[0]

    with open(LOG_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.utcnow().isoformat(),
            user_id,
            version,
            str(data['features']),
            int(prediction),
            true_label,
        ])

    return jsonify({'version': version, 'prediction': int(prediction)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
