@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;%PATH%"
set "LLAMA_MMAP_TRIM_GPU=1"
set "LLAMA_INKLING_BANDED=1"
rem Q4 KV is a separate lower-memory configuration. Default launcher retains Q8 KV.
"%~dp0llama-server.exe" ^
 -m "C:\Users\liang\Downloads\gguf\Inkling-2-Mini-UD-Q2_K_XL.gguf" ^
 -a inkling-2-mini -c 65536 -ngl 99 --fit off ^
 -ot "blk\.([0-6]|9|1[89]|2[0-3])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU" ^
 -ctk q4_0 -ctv q4_0 -fa on -b 2048 -ub 512 -np 1 ^
 -t 8 -tb 8 --cpu-mask 5555 --cpu-mask-batch 5555 --cpu-strict 1 --cpu-strict-batch 1 ^
 --load-mode mmap --no-repack --cache-ram 0 --ctx-checkpoints 2 --jinja ^
 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 ^
 --host 0.0.0.0 --port 18081 %*
pause
