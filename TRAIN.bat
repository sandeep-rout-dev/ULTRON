@echo off
rem Trains ULTRON-small, or carries on from the last save (about every 8 minutes).
rem The first time it builds the 1B tokens of training data, which takes about an hour.
rem Safe to open twice: the second copy sees the first and stops.
rem To stop: press Ctrl+C in this window, wait for "saved 'latest'", then close it.
title ULTRON-small training
cd /d "%~dp0"
set PYTHONUTF8=1
set PY="C:\ULTRON_DATA\envs\cpu\Scripts\python.exe"
if exist "C:\ULTRON_DATA\shards\small_v1_1b_v2\data_report.json" goto train
echo Building the training data first. This takes about an hour.
%PY% -u scripts\export_simplewiki.py C:/ULTRON_DATA/raw/simplewiki/simplewiki-20261201-pages-articles.xml.bz2 || goto failed
%PY% -u scripts\prepare_data.py config\data\small_mix_1b.yaml || goto failed
:train
%PY% -u scripts\pretrain.py config\train\small_v1.yaml
pause
exit /b
:failed
echo The data could not be built. Nothing was trained.
pause
