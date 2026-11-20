@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [setup] 未发现 .venv，正在创建并安装依赖...
  python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
echo.
echo  === 运行全部测试 ===
".venv\Scripts\python.exe" -m pytest tests -v %*
echo.
echo  === 核心自检 ===
".venv\Scripts\python.exe" -m lite3_arena selftest %*
pause
