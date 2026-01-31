@echo off
setlocal
rem Define repo directory without trailing backslash
set "REPO_DIR=%~dp0"
set "REPO_DIR=%REPO_DIR:~0,-1%"

rem Performance and Debugging Section
rem =================================
rem Enable CUDA_LAUNCH_BLOCKING for detailed error reports, but it hurts performance.
rem set "CUDA_LAUNCH_BLOCKING=1"
rem set "TORCH_USE_CUDA_DSA=1"

echo Checking for virtual environment...
if not exist "venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run install.bat first to set up the environment.
    echo.
    echo Make sure you're in the chatterbox repository directory.
    pause
    exit /b 1
)

echo Checking repository structure...
if not exist "gradio_tts_app_audiobook.py" (
    echo ERROR: gradio_tts_app_audiobook.py not found!
    echo Please make sure you're in the chatterbox repository root.
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo CPU-only mode enforced
set CUDA_VISIBLE_DEVICES=

echo Cleaning old audio temp files...
del /Q "%TEMP%\*.wav" 2>nul
del /Q "audiobook_projects\*.wav" 2>nul
if exist "%TEMP%\gradio" (
    echo Deleting Gradio temporary cache...
    rmdir /S /Q "%TEMP%\gradio"
)


echo.
echo Starting Chatterbox TTS Audiobook Edition...
echo Features: Voice Library, Character Management, Audiobook Tools, VC-to-VC
echo Audio Cleaning Available in "Clean Samples" Tab
echo VC-to-VC Available in "VC to VC" Tab
echo This may take a moment to load the models...
echo.
echo Current directory: %CD%
echo Python environment: %CD%\venv
echo Voice library will be created at: %CD%\voice_library
echo.

python launchers\launch_local_app.py
pause

echo.
echo Chatterbox TTS Audiobook Edition has stopped.
echo Deactivating virtual environment...
deactivate
echo.
echo Thanks for using Chatterbox TTS Audiobook Edition! 🎧✨
echo Your voice profiles are saved in the voice_library folder.
echo Audio cleaning features are in the "Clean Samples" tab!
pause