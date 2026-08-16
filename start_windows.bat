@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title LLM Eval Launcher

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_dashboard.ps1"
if errorlevel 1 (
  echo.
  echo [ERROR] 启动失败。请保留本窗口中的错误信息以便排查。
  pause
  exit /b 1
)
exit /b 0
