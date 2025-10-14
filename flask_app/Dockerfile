FROM python:3.10-slim

# Buat direktori kerja di dalam container
WORKDIR /app

# Salin semua folder penting dari luar (parent directory)
COPY .. /app

# Install library yang dibutuhkan
RUN pip install flask pandas numpy

# Buka port Flask
EXPOSE 5000

# Jalankan aplikasi
CMD ["python3", "flask_app/app.py"]









