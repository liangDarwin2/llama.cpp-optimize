@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-moe.ps1" -ModelPath "C:\Users\liang\Downloads\gguf\GLM-4.7-Flash-Q2_K.gguf" -Alias "glm-4.7-flash" -Context 65536 -KVType q8_0 -UBatch 1024 -ReserveMiB 1024 %*
pause
