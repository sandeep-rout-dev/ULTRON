@echo off
rem Trains ULTRON-small, or carries on from the last save (about every 8 minutes).
rem Safe to open twice: the second copy sees the first and stops.
rem To stop: press Ctrl+C in this window, wait for "saved 'latest'", then close it.
title ULTRON-small training
cd /d "%~dp0"
set PYTHONUTF8=1
"C:\ULTRON_DATA\envs\cpu\Scripts\python.exe" -u scripts\pretrain.py config\train\small_v1.yaml
pause
