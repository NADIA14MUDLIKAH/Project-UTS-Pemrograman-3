import numpy as np

class LinearRegressionMatrix:
    def __init__(self, X=None, y=None):
        """
        Kelas untuk melakukan regresi linear sederhana menggunakan operasi matriks.
        Parameter:
        - X: array 2D (fitur/input)
        - y: array 1D atau 2D (target/output)
        """
        self.X = X
        self.y = y
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X=None, y=None):
        """
        Melatih model regresi linear.
        Jika X dan y tidak diberikan, gunakan data dari konstruktor.
        """
        # Jika data diberikan saat pemanggilan
        if X is not None and y is not None:
            self.X = X
            self.y = y

        # Pastikan data tersedia
        if self.X is None or self.y is None:
            raise ValueError("Data X dan y belum diberikan.")

        # Tambahkan kolom 1 di depan X untuk menghitung intercept (bias)
        X_b = np.c_[np.ones((self.X.shape[0], 1)), self.X]

        # Hitung parameter (theta) menggunakan Normal Equation
        theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(self.y)

        # Simpan hasil ke atribut model
        self.intercept_ = theta_best[0]
        self.coef_ = theta_best[1:]

        return self

    def predict(self, X_new):
        """
        Melakukan prediksi berdasarkan input baru.
        """
        if self.coef_ is None or self.intercept_ is None:
            raise ValueError("Model belum dilatih. Jalankan fit() terlebih dahulu.")

        # Tambahkan kolom 1 untuk intercept
        X_new_b = np.c_[np.ones((X_new.shape[0], 1)), X_new]

        # Prediksi menggunakan hasil theta (intercept + slope)
        return X_new_b.dot(np.r_[self.intercept_, self.coef_].reshape(-1, 1))

