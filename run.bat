@echo off
echo Installing required libraries ...
python -m pip install -r requirements.txt
echo.
python main.py
echo.
echo To open the web interface run:  python main.py web
pause
