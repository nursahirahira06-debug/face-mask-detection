@echo off
title Face Mask Detection
cd /d "%~dp0"
echo ==========================================
echo       FACE MASK DETECTION SYSTEM
echo ==========================================
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo Python belum terpasang atau belum masuk PATH.
  echo Silakan instal Python 3.10 atau 3.11 terlebih dahulu.
  pause
  exit /b 1
)
echo Memeriksa dan memasang library yang diperlukan...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Instalasi library gagal. Periksa koneksi internet.
  pause
  exit /b 1
)
echo.
echo Menjalankan aplikasi...
python -m streamlit run app.py
pause
