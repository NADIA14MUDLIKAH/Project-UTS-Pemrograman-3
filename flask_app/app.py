import sys
import os
from flask import Flask, request, render_template
import pandas as pd
import numpy as np

# ✅ Tambahkan path absolut ke folder induk agar bisa impor matrix_app
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from matrix_app.regression import LinearRegressionMatrix

app = Flask(__name__)

# Path ke CSV (relatif terhadap file app.py)
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'suhu.csv')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediksi = None

    # 📊 Baca dataset suhu
    data = pd.read_csv(DATA_PATH)
    waktu = data['waktu'].tolist()
    suhu = data['suhu'].tolist()

    if request.method == 'POST':
        jam = float(request.form['jam'])

        # Buat model regresi dan latih
        X = data['waktu'].values.reshape(-1, 1)
        y = data['suhu'].values
        model = LinearRegressionMatrix(X, y)
        model.fit()

        # Prediksi suhu berdasarkan jam yang dimasukkan
        prediksi = model.predict(np.array([[jam]]))[0][0]

    # 🔹 Kirim data waktu & suhu untuk ditampilkan di Chart.js
    return render_template('index.html', prediksi=prediksi, waktu=waktu, suhu=suhu)

if __name__ == '__main__':
    # Jalankan server Flask
    app.run(host='0.0.0.0', port=5000, debug=True)

