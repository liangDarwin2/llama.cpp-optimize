@echo off
setlocal
cd /d "%~dp0"
set "LLAMA_BONSAI_128=1"
set "LLAMA_ATTN_ROT_DISABLE=1"
set "CUDA_CACHE_DISABLE=1"
set "GGML_CUDA_REQUIRE_PINNED=1"
set "GGML_CUDA_NO_PINNED=0"
set "LLAMA_MMAP_TRIM_GPU=1"
set "LLAMA_MMAP_PREFETCH=0"
set "LLAMA_ARG_LOG_FILE="
set "LLAMA_ARG_SLOT_SAVE_PATH="
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;%PATH%"
"%~dp0bonsai\llama-server.exe" ^
 -m "C:\Users\liang\Downloads\gguf\Ternary-Bonsai-2-27B-PTQ1_0.gguf" ^
 --alias qwen3.8-27b -c 131072 -ngl 99 --fit off ^
 -ctk q4_0 -ctv q4_0 -fa on -rea auto ^
 --reasoning-effort default --reasoning-format deepseek ^
 -b 1024 -ub 512 -np 1 -cram 0 -ctxcp 0 ^
 --threads 8 --threads-batch 8 --cpu-mask 5555 --cpu-mask-batch 5555 ^
 --cpu-strict 1 --cpu-strict-batch 1 --no-repack ^
 --load-mode mmap --no-cache-idle-slots --jinja ^
 --host 0.0.0.0 --port 18081 ^
 --chat-template-file "C:\Users\liang\llama-config\qwen35-patched.jinja" %*
pause
