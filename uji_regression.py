import pandas as pd
import numpy as np
from matrix_app.regression import LinearRegressionMatrix

# --- Load data ---
data = pd.read_csv('data/suhu.csv')
X = data['waktu'].values.reshape(-1, 1)
y = data['suhu'].values

# --- Buat model dan latih ---
model = LinearRegressionMatrix()
model.fit(X, y)

# --- Prediksi dan tampilkan hasil ---
pred = model.predict(X)
print("Koefisien:", model.coef_)
print("Intercept:", model.intercept_)
print("Prediksi pertama:", pred[0])
