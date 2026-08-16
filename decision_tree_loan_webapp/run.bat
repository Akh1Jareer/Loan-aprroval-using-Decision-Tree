@echo off
title Loan Approval Predictor - Decision Tree
echo.
echo Installing required packages...
pip install -r requirements.txt
echo.
echo Starting the web interface...
echo.
echo Open this address in Chrome:
echo http://127.0.0.1:5000
echo.
echo Press Ctrl+C in this window to stop the server.
python app.py
pause
