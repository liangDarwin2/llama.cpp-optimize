@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-moe.ps1" -ModelPath "C:\Users\liang\Downloads\gguf\gpt-oss-20b-Q4_0.gguf" -Alias "gpt-oss-20b" -Context 65536 -KVType q4_0 -UBatch 1024 -ReserveMiB 1024 %*
pause
