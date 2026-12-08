# apps -- the two product binaries. Wave 1 ships runnable stubs so Gate G0
# (`--version`) and G1 (`--selftest-gguf`) pass before the engine exists.

add_executable(qwengine-rocm cli/main.cpp)
qwr_cxx_target(qwengine-rocm)
qwr_internal_includes(qwengine-rocm)
target_link_libraries(qwengine-rocm PRIVATE qwr_io qwr_core spdlog::spdlog qwr_json)
target_compile_definitions(qwengine-rocm PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")

add_executable(qwengine-rocm-serve serve/main.cpp)
qwr_cxx_target(qwengine-rocm-serve)
qwr_internal_includes(qwengine-rocm-serve)
target_link_libraries(qwengine-rocm-serve PRIVATE qwr_serve qwr_json spdlog::spdlog ws2_32)
target_compile_definitions(qwengine-rocm-serve PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")

if(QWR_BUILD_BENCH)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/qwengine_bench.cpp)
    add_executable(qwengine-rocm-bench bench/qwengine_bench.cpp)
    qwr_cxx_target(qwengine-rocm-bench)
    qwr_internal_includes(qwengine-rocm-bench)
    target_link_libraries(qwengine-rocm-bench PRIVATE qwr_serve_protocol qwr_model Threads::Threads)
    target_compile_definitions(qwengine-rocm-bench PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")
  endif()
endif()
