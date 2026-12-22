@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cl /nologo /std:c++20 /O2 /EHsc /I"%~dp0" "%~dp0placement_test.cpp" /Fe:"%~dp0placement_test.exe" /Fo:"%~dp0placement_test.obj"
if errorlevel 1 exit /b 1
"%~dp0placement_test.exe"
