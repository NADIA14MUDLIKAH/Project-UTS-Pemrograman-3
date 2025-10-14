import sys
import os
from flask import Flask, request, render_template
import pandas as pd
import numpy as np

# ✅ Tambahkan path agar bisa impor matrix_app
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from matrix_app.regression import LinearRegressionMatrix

app = Flask(__name__)

# Path ke dataset CSV
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'suhu.csv')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediksi = None

    # 📊 Baca dataset suhu
    data = pd.read_csv(DATA_PATH)
    waktu = data['waktu'].tolist()
    suhu = data['suhu'].tolist()

    # Siapkan data untuk regresi
    X = np.array(waktu).reshape(-1, 1)
    y = np.array(suhu).reshape(-1, 1)
    model = LinearRegressionMatrix(X, y)
    model.fit()

    # Ambil slope & intercept dari model
    slope = model.coef_[0][0]
    intercept = model.intercept_[0]

    # Jika user input jam, lakukan prediksi
    if request.method == 'POST':
        jam = float(request.form['jam'])
        prediksi = model.predict(np.array([[jam]]))[0][0]

    # Kirim semua variabel ke template
    return render_template(
        'index.html',
        prediksi=prediksi,
        waktu=waktu,
        suhu=suhu,
        slope=slope,
        intercept=intercept
    )

if __name__ == '__main__':
    # Jalankan server Flask
    app.run(host='0.0.0.0', port=5000, debug=True)


