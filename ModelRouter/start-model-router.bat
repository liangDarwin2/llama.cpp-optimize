@echo off
setlocal
cd /d "%~dp0"
set "CUDA_CACHE_DISABLE=1"
set "LLAMA_MMAP_PREFETCH=0"
set "LLAMA_TRIM_MAPPED_EXPERTS="
set "GGML_CPU_GPTOSS20_VNNI="
set "GGML_CPU_GLM47_FLASH="
set "GGML_CPU_MUSE_GLIMMER="
set "LLAMA_ROUTER_BONSAI=1"
set "LLAMA_BONSAI_128="
set "LLAMA_ARG_LOG_FILE="
set "LLAMA_ARG_SLOT_SAVE_PATH="
set "LLAMA_ROUTER_HKV=1"
set "ROUTER_DIR=..\experiments\build-puli-sm120\bin"
if not exist "%~dp0%ROUTER_DIR%\llama-server.exe" (
    echo Missing HorizonKV-Lite build. Build llama-server in experiments\build-puli-sm120.
    exit /b 1
)
set "ROUTER_PRESET=%~dp0models.ini"
if not defined LLAMA_INKLING_FUSED_CLIP set "LLAMA_INKLING_FUSED_CLIP=1"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;%PATH%"
"C:\Users\liang\AppData\Roaming\uv\python\cpython-3.13-windows-x86_64-none\python.exe" -B "%~dp0configure.py" --output "%ROUTER_PRESET%"
if errorlevel 1 exit /b %errorlevel%
"%~dp0router-launcher.exe" "%~dp0%ROUTER_DIR%\llama-server.exe" --models-preset "%ROUTER_PRESET%" --models-max 1 --models-autoload --host 0.0.0.0 --port 18081 %*
exit /b %errorlevel%
