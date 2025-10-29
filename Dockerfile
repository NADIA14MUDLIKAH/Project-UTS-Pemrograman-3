FROM python:3.10-slim

WORKDIR /app

# Copy semua folder ke dalam /app (termasuk flask_app dan matrix_app)
COPY . /app

# Install dependensi
RUN pip install --no-cache-dir flask pandas numpy

# Jalankan Flask dari folder flask_app
CMD ["python3", "flask_app/app.py"]

