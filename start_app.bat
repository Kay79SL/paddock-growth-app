@echo off
rem Starts the online copy of the app on this PC, to test it. Close this window to stop it.
cd /d "%~dp0"
python -c "import streamlit, altair, pandas, networkx, anthropic, matplotlib, plotly" 2>nul || python -m pip install -r requirements.txt
python -m streamlit run paddock_growth_app.py --server.address localhost
pause
