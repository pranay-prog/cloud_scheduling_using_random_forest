@echo off
REM Opens the UA-GGk interactive demo in your browser (close this window to stop it)
cd /d "%~dp0"
python -m pip show streamlit >nul 2>&1 || python -m pip install streamlit numpy scipy pandas scikit-learn matplotlib altair
python -m streamlit run app.py
pause
