@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [setup] 未发现 .venv，正在创建虚拟环境...
  where python >nul 2>nul
  if errorlevel 1 (
    echo [error] 找不到 Python。请先安装 Python 3.11+ 并加入 PATH。
    pause
    exit /b 1
  )
  python -m venv .venv
  if errorlevel 1 ( pause & exit /b 1 )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 ( pause & exit /b 1 )
)

echo.
echo  ============================================================
echo   Lite3 对抗策略仿真平台  --  正在启动 Web 界面...
echo   浏览器将自动打开；关闭本窗口即退出。
echo  ============================================================
echo.
".venv\Scripts\python.exe" -m lite3_arena app %*
pause
