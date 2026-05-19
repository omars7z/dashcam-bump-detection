@echo off
cd /d "%~dp0"
echo Using project venv for training...
venv\Scripts\python.exe scripts\run_bump_pipeline.py --epochs-yolo 12 --epochs-frcnn 10 --max-frames 80
pause
