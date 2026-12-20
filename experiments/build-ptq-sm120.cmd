@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "VSLANG=1033"
set "PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%"
cd /d "%~dp0engine"
cmake -S . -B ..\build-ptq-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DGGML_NATIVE=ON -DGGML_AVX_VNNI=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON
if errorlevel 1 exit /b 1
"C:\Users\liang\AppData\Roaming\uv\python\cpython-3.13-windows-x86_64-none\python.exe" ..\fix_msvc_deps.py ..\build-ptq-sm120
if errorlevel 1 exit /b 1
cmake --build ..\build-ptq-sm120 --parallel 3 --target llama-server llama-bench llama-perplexity test-backend-ops test-llama-archs test-ptq1_0-element-map test-ptq1_0-cuda-dot test-cuda-host-buffer test-quantize-fns
exit /b %errorlevel%
