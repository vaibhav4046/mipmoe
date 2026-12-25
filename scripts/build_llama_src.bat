@echo off
rem Builds the patched llama.cpp in tools/llama_src. Needs Visual Studio 2022 (or its Build Tools) with C++ and CMake, and CUDA.
cd /d "%~dp0.."
if not exist tools\llama_src\CMakeLists.txt echo error: tools\llama_src is missing. README.md, "Building the engine", has the three git commands.& exit /b 1
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
set "VS="
for /f "delims=" %%i in ('vswhere -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%i"
if "%VS%"=="" echo error: Visual Studio 2022 with C++ not found. Install its Build Tools with "Desktop development with C++".& exit /b 1
if "%CUDA_PATH%"=="" echo error: CUDA_PATH is not set. Install the NVIDIA CUDA Toolkit.& exit /b 1
rem the kernels are compiled for the card in this machine; set CUDA_ARCH to build for another one
if "%CUDA_ARCH%"=="" for /f "delims=" %%i in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader') do if not defined CUDA_ARCH set "CUDA_ARCH=%%i"
if "%CUDA_ARCH%"=="" echo error: nvidia-smi found no NVIDIA card. Set CUDA_ARCH, for example 86.& exit /b 1
set "CUDA_ARCH=%CUDA_ARCH:.=%"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "VSCMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%VSCMAKE%\Ninja;%CUDA_PATH%\bin;%PATH%"
set CMAKE="%VSCMAKE%\CMake\bin\cmake.exe"
echo Visual Studio: %VS%
echo CUDA: %CUDA_PATH%, architecture %CUDA_ARCH%
set COMMON=-G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_OPENMP=ON
%CMAKE% -S tools/llama_src -B tools/llama_src/build %COMMON% -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH%
if errorlevel 1 exit /b 1
%CMAKE% --build tools/llama_src/build --target llama-server -j 6
if errorlevel 1 exit /b 1

rem The CPU kernels are faster when clang compiles them (nvcc needs MSVC for the rest), so only ggml-cpu.dll is rebuilt.
rem Skipped, keeping the MSVC library, without clang or on a CPU without AVX-VNNI and BMI2.
set "CLANG=%ProgramFiles%\LLVM\bin\clang-cl.exe"
for %%c in (clang-cl.exe) do if not "%%~$PATH:c"=="" set "CLANG=%%~$PATH:c"
if not exist "%CLANG%" goto :msvc
rem clang links the LLVM OpenMP runtime: without it the library would not load
set "OMP=%SystemRoot%\System32\libomp140.x86_64.dll"
if not exist "%OMP%" goto :msvc
"%CLANG%" /clang:-march=native /clang:-dM /E /TC NUL | findstr /c:"__AVXVNNI__" >nul || goto :msvc
"%CLANG%" /clang:-march=native /clang:-dM /E /TC NUL | findstr /c:"__BMI2__" >nul || goto :msvc
set "CLANG=%CLANG:\=/%"
%CMAKE% -S tools/llama_src -B tools/llama_src/build-cpu %COMMON% -DGGML_CUDA=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF "-DCMAKE_C_COMPILER=%CLANG%" "-DCMAKE_CXX_COMPILER=%CLANG%" "-DCMAKE_C_FLAGS=/clang:-mavx2 /clang:-mbmi2 /clang:-mavxvnni /DGGML_Q2_0_ROWS" "-DCMAKE_CXX_FLAGS=/clang:-mavx2 /clang:-mbmi2 /clang:-mavxvnni /DGGML_Q2_0_ROWS /EHsc"
if errorlevel 1 goto :msvc
%CMAKE% --build tools/llama_src/build-cpu --target ggml-cpu -j 6
if errorlevel 1 goto :msvc
copy /y tools\llama_src\build-cpu\bin\ggml-cpu.dll tools\llama_src\build\bin\ >nul
copy /y "%OMP%" tools\llama_src\build\bin\ >nul
echo CPU kernels: clang
exit /b 0

:msvc
echo CPU kernels: MSVC
exit /b 0
