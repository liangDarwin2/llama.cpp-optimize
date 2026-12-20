@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++17 /W4 /O2 /MT /EHsc "%~dp0router-launcher.cpp" /Fo"%TEMP%\modelrouter-launcher-%RANDOM%.obj" /Fe"%~dp0router-launcher.exe" /link /INCREMENTAL:NO
exit /b %errorlevel%
