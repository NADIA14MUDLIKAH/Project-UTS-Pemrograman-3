import pandas as pd
import numpy as np
from matrix_app.regression import LinearRegressionMatrix

data = pd.read_csv('data/suhu.csv')
X = data['waktu'].values.reshape(-1,1)
y = data['suhu'].values

model = LinearRegressionMatrix(X, y)
model.fit()

print("Koefisien regresi:")
print(model.coef_)

prediksi = model.predict(np.array([[11],[12],[13]]))
print("Prediksi suhu jam 11-13:")
print(prediksi)
