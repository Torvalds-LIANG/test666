@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Lite3 对抗策略仿真平台
cd /d "%~dp0"

echo.
echo  ============================================================
echo   Lite3 对抗策略仿真平台  -  正在启动 Web 界面
echo   (关闭本窗口即退出；浏览器会自动打开)
echo  ============================================================
echo.

set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto have_venv

echo [setup] 未发现 .venv，正在创建虚拟环境...
set "BASEPY="
where py >nul 2>nul && set "BASEPY=py -3"
if not defined BASEPY (
  where python >nul 2>nul && set "BASEPY=python"
)
if not defined BASEPY (
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "BASEPY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
if not defined BASEPY (
  echo [error] 找不到 Python 3.11+。请先安装 Python 并加入 PATH，或手动运行 setup_env.sh。
  pause
  exit /b 1
)
%BASEPY% -m venv .venv
if errorlevel 1 (
  echo [error] 创建虚拟环境失败。
  pause
  exit /b 1
)
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [error] 依赖安装失败，请检查网络后重试。
  pause
  exit /b 1
)

:have_venv
echo [info] 使用 Python: %PY%
echo [info] 启动中...（首次启动约需 3~10 秒；若浏览器未自动打开，请手动访问下方 URL）
echo.
"%PY%" -m lite3_arena app %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
  echo [error] 服务异常退出（退出码 %RC%），请把上面的错误信息反馈给开发者。
) else (
  echo [info] 服务已停止。
)
pause
exit /b %RC%
