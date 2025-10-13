import numpy as np
from matrix_app.matrix import Matrix

class LinearRegressionMatrix:
    def __init__(self, X, y):
        self.X = np.c_[np.ones(len(X)), X]  # Tambahkan 1 untuk intercept
        self.y = y.reshape(-1, 1)
        self.coef_ = None

    def fit(self):
        X_mat = Matrix(self.X)
        y_mat = Matrix(self.y)
        XtX = X_mat.transpose().data @ X_mat.data
        XtX_inv = Matrix(XtX).inverse().data
        XtY = X_mat.transpose().data @ y_mat.data
        self.coef_ = XtX_inv @ XtY

    def predict(self, X_new):
        X_new = np.c_[np.ones(len(X_new)), X_new]
        return X_new @ self.coef_
