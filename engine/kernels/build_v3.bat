@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%
nvcc -O3 --use_fast_math -arch=sm_86 "%~dp0lod_bitplane_gemv_v3.cu" -o "%~dp0lod_bitplane_gemv_v3_bench.exe"
