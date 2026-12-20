@echo off
setlocal
cd /d "%~dp0"
set "CUDA_CACHE_DISABLE=1"
set "LLAMA_MMAP_PREFETCH=0"
set "LLAMA_ARG_LOG_FILE="
set "LLAMA_ARG_SLOT_SAVE_PATH="
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;%PATH%"
"%~dp0rollback-8be6450\bin\llama-server.exe" --models-preset "%~dp0rollback-8be6450\models.ini" --models-max 1 --models-autoload --host 0.0.0.0 --port 18081 %*
pause
