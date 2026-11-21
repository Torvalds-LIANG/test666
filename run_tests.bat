@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Lite3 对抗策略仿真平台 - 测试
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [setup] 未发现 .venv，正在创建并安装依赖...
  set "BASEPY="
  where py >nul 2>nul && set "BASEPY=py -3"
  if not defined BASEPY (
    where python >nul 2>nul && set "BASEPY=python"
  )
  if not defined BASEPY (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "BASEPY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  )
  if not defined BASEPY (
    echo [error] 找不到 Python 3.11+。
    pause
    exit /b 1
  )
  %BASEPY% -m venv .venv
  "%PY%" -m pip install --upgrade pip
  "%PY%" -m pip install -r requirements.txt
)

echo.
echo  === 全量测试（574 项，约 1~2 分钟） ===
"%PY%" -m pytest tests -v %*
set "RC=%ERRORLEVEL%"
echo.
echo  === 核心自检 ===
"%PY%" -m lite3_arena selftest
echo.
if not "%RC%"=="0" (
  echo [warn] 测试存在失败项，请查看上面的输出。
) else (
  echo [ok] 测试全部通过。
)
pause
exit /b %RC%
