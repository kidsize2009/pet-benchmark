@echo off
chcp 65001 >nul
title PawScreen archive
echo Copying the PawScreen materials to Google Drive. Nothing is deleted.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0sync_archive.ps1"
echo.
pause
