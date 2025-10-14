import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from flask import Flask, request, jsonify, render_template
from matrix_app.regression import LinearRegressionMatrix
import pandas as pd
import numpy as np

app = Flask(__name__)

# Path ke CSV yang aman di Docker
DATA_PATH = '/app/data/suhu.csv'

@app.route('/', methods=['GET', 'POST'])
def index():
    prediksi = None
    if request.method == 'POST':
        jam = float(request.form['jam'])
        # Pakai path absolut
        data = pd.read_csv(DATA_PATH)
        X = data['waktu'].values.reshape(-1, 1)
        y = data['suhu'].values
        model = LinearRegressionMatrix(X, y)
        model.fit()
        prediksi = model.predict(np.array([[jam]]))[0][0]
    return render_template('index.html', prediksi=prediksi)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)


