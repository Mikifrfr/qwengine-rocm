# qwengine-rocm -- clean-room C++20 / HIP port of qwengine for Windows + gfx1101.
#
# The one hard invariant: this tree contains no CUDA. Every device translation unit is
# compiled by the ROCm clang (HIP language) and every host TU sees <hip/hip_runtime.h>.
cmake_minimum_required(VERSION 3.28)

# gfx1101 only: fail early, exactly like the source project fails for anything but sm_120a.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1101 CACHE STRING "HIP architectures to build" FORCE)
endif()
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1101")
  message(FATAL_ERROR "qwengine-rocm supports only gfx1101; got '${CMAKE_HIP_ARCHITECTURES}'")
endif()

project(qwengine-rocm VERSION 0.1.0 LANGUAGES C CXX HIP)

# Win32 hygiene for every target (vendored code included): no min/max macros, lean headers.
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(QWR_BUILD_TESTS "Build qwengine-rocm tests" OFF)
option(QWR_BUILD_BENCH "Build qwengine-rocm-bench" OFF)
option(QWR_ENABLE_LOOP "Build recurrent-depth loop support" OFF)
option(QWR_BUILD_STUBS  "Build Wave-1 stub targets for not-yet-landed directories" ON)

# CITADEL III / Order III: opt-in ISA turbo. Default OFF keeps the -O3 baseline
# byte-for-byte in behaviour (no -march, no extra device flags) so 0/96 parity
# and the prefill gate are untouched unless requested with -DQWR_RDNA3_TURBO=ON.
option(QWR_RDNA3_TURBO
  "Opt-in gfx1101 host/device ISA turbo: -march=native + RDNA3 LLVM-23 peepholes (arithmetic-neutral)" OFF)
set(QWR_HOST_MARCH "native" CACHE STRING
  "Host -march/-mtune value used when QWR_RDNA3_TURBO=ON (native | x86-64-v3 | ...)")
set(QWR_RDNA3_EXTRA_HOST_FLAGS "" CACHE STRING
  "Extra host compiler flags appended when QWR_RDNA3_TURBO=ON (space separated)")
set(QWR_RDNA3_EXTRA_DEVICE_FLAGS "" CACHE STRING
  "Extra HIP/device compiler flags appended when QWR_RDNA3_TURBO=ON (space separated)")

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwr_link=1)
  set(CMAKE_JOB_POOL_LINK qwr_link)
endif()

include(cmake/hip.cmake)
include(cmake/Dependencies.cmake)

# Where the real GGUF assets live; consumed by --selftest-gguf and tests/test_gguf.
if(NOT DEFINED QWR_MODELS_DIR)
  get_filename_component(QWR_MODELS_DIR "${PROJECT_SOURCE_DIR}/../models/qwen4_true" ABSOLUTE)
endif()
set(QWR_MODELS_DIR "${QWR_MODELS_DIR}" CACHE PATH "Qwen4 GGUF model directory")

add_subdirectory(src)
add_subdirectory(apps)
if(QWR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "qwengine-rocm: build type ${CMAKE_BUILD_TYPE}, HIP arch ${CMAKE_HIP_ARCHITECTURES}")
message(STATUS "qwengine-rocm: QWR_RDNA3_TURBO=${QWR_RDNA3_TURBO} (host -march=${QWR_HOST_MARCH})")
message(STATUS "qwengine-rocm: third-party root ${QWR_THIRD_PARTY}")
