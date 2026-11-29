@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"

pushd "%~dp0"
if errorlevel 1 (
  echo ERROR: Cannot open the application folder.
  echo Move the extracted folder to a simple path such as C:\MathSolver.
  pause
  exit /b 1
)

if exist ".venv\Scripts\python.exe" goto run_app

where py >nul 2>nul
if not errorlevel 1 (
  set "PY=py -3"
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo ERROR: Python 3 was not found.
    echo Install Python 3.10 or newer and enable the PATH option.
    pause
    popd
    exit /b 1
  )
  set "PY=python"
)

echo Creating the Python environment...
%PY% -m venv .venv
if errorlevel 1 (
  echo ERROR: Could not create the Python environment.
  pause
  popd
  exit /b 1
)

:run_app
if exist ".venv\.deps_installed" goto launch

echo Installing required packages. Internet connection is needed.
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto install_error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto install_error
> ".venv\.deps_installed" echo ok

:launch
echo Starting Math Solver. Keep this window open while using the app.
".venv\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
if errorlevel 1 (
  echo.
  echo The application stopped with an error. Read the message above.
  pause
)
popd
exit /b

:install_error
echo ERROR: Package installation failed. Check your internet connection and try again.
pause
popd
exit /b 1
