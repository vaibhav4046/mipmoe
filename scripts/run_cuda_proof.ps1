cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DMIPMOE_ENABLE_CUDA=ON
cmake --build engine/build --config Release
.\engine\build\Release\lod_bitplane_gemv_bench.exe; nsys profile -o benchmarks\traces\mipmoe_sm86 .\engine\build\Release\lod_bitplane_gemv_bench.exe
