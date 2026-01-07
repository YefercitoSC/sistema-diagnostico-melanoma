@echo off
echo ===================================================
echo   INICIANDO SISTEMA DE DIAGNOSTICO DE MELANOMA AI
echo ===================================================
echo.
echo Verificando instalacion de Streamlit...
py -m pip install streamlit scikit-learn pandas numpy seaborn matplotlib > nul 2>&1

echo Iniciando interfaz grafica...
py -m streamlit run app.py
pause
