@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0"
set "CUDA_CACHE_DISABLE=1"
nvcc -std=c++17 -arch=sm_120a -O3 --use_fast_math -Xcompiler=/utf-8 -Iengine\ggml\include -Iengine\ggml\src test-puli-kernels.cu -o build-puli-sm120\test-puli-kernels.exe
if errorlevel 1 exit /b 1
build-puli-sm120\test-puli-kernels.exe
exit /b %errorlevel%
