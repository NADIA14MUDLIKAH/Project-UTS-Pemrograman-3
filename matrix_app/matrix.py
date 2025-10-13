import csv
import numpy as np

class Matrix:
    def __init__(self, data):
        self.data = np.array(data, dtype=float)

    def transpose(self):
        return Matrix(self.data.T)

    def inverse(self):
        if np.linalg.det(self.data) == 0:
            raise ValueError("Matriks tidak memiliki invers.")
        return Matrix(np.linalg.inv(self.data))

    @staticmethod
    def from_csv(file_path):
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)
            data = [list(map(float, row)) for row in reader]
        return Matrix(data)

    def __repr__(self):
        return str(self.data)
