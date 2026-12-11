# cmake/Dependencies.cmake -- HIP runtime, threads, and the vendored header-only deps.
#
# third_party is NOT copied. We reuse ext/qwengine/third_party in place (100,709 LOC of
# audited, pinned code) unless a local third_party/ already provides the same tree.

find_package(Threads REQUIRED)
find_package(hip REQUIRED CONFIG)   # hip::host, hip::device (ROCm 7.x SDK)

if(NOT DEFINED QWR_THIRD_PARTY AND DEFINED ENV{QWR_THIRD_PARTY})
  set(QWR_THIRD_PARTY "$ENV{QWR_THIRD_PARTY}")
endif()
if(NOT DEFINED QWR_THIRD_PARTY)
  if(EXISTS ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib/httplib.h)
    set(QWR_THIRD_PARTY ${PROJECT_SOURCE_DIR}/third_party)
  elseif(EXISTS ${PROJECT_SOURCE_DIR}/../ext/qwengine/third_party/cpp-httplib/httplib.h)
    get_filename_component(QWR_THIRD_PARTY
      ${PROJECT_SOURCE_DIR}/../ext/qwengine/third_party ABSOLUTE)
  else()
    message(FATAL_ERROR
      "no third_party tree found: set -DQWR_THIRD_PARTY=<path to qwengine/third_party>")
  endif()
endif()
set(QWR_THIRD_PARTY ${QWR_THIRD_PARTY} CACHE PATH "Vendored third-party root")

# ROCm include root (hip/hip_runtime.h, hip/hip_bfloat16.h, roctx.h).
if(DEFINED ENV{QWR_ROCM_SDK} AND EXISTS "$ENV{QWR_ROCM_SDK}/include/hip/hip_runtime.h")
  set(QWR_HIP_INCLUDE_DIR "$ENV{QWR_ROCM_SDK}/include")
elseif(DEFINED HIP_INCLUDE_DIR AND EXISTS ${HIP_INCLUDE_DIR}/hip/hip_runtime.h)
  set(QWR_HIP_INCLUDE_DIR ${HIP_INCLUDE_DIR})
elseif(EXISTS ${PROJECT_SOURCE_DIR}/../rocm-venv/Lib/site-packages/_rocm_sdk_devel/include/hip/hip_runtime.h)
  set(QWR_HIP_INCLUDE_DIR
    ${PROJECT_SOURCE_DIR}/../rocm-venv/Lib/site-packages/_rocm_sdk_devel/include)
else()
  message(FATAL_ERROR "cannot locate the ROCm HIP include directory")
endif()
get_filename_component(QWR_HIP_ROOT ${QWR_HIP_INCLUDE_DIR} DIRECTORY)
set(QWR_HIP_BIN_DIR ${QWR_HIP_ROOT}/bin)

# ROCm Python wheels keep the device library in a sibling _rocm_sdk_core package.
if(NOT DEFINED QWR_HIP_DEVICE_LIB_DIR AND DEFINED ENV{QWR_ROCM_SDK})
  get_filename_component(_qwr_sdk_parent "$ENV{QWR_ROCM_SDK}" DIRECTORY)
  if(EXISTS "${_qwr_sdk_parent}/_rocm_sdk_core/lib/llvm/amdgcn/bitcode")
    set(QWR_HIP_DEVICE_LIB_DIR
      "${_qwr_sdk_parent}/_rocm_sdk_core/lib/llvm/amdgcn/bitcode"
      CACHE PATH "ROCm device-library bitcode directory")
  endif()
endif()

# qwr_hip: the single interface every target links. It carries the platform define (needed
# when clang compiles host .cpp with <hip/hip_runtime.h>) and the HIP include root.
add_library(qwr_hip INTERFACE)
target_compile_definitions(qwr_hip INTERFACE __HIP_PLATFORM_AMD__=1)
target_include_directories(qwr_hip SYSTEM INTERFACE ${QWR_HIP_INCLUDE_DIR})
target_link_libraries(qwr_hip INTERFACE hip::host Threads::Threads)

add_library(qwr_json INTERFACE)
target_include_directories(qwr_json INTERFACE ${QWR_THIRD_PARTY})

add_library(qwr_httplib INTERFACE)
target_include_directories(qwr_httplib INTERFACE ${QWR_THIRD_PARTY}/cpp-httplib)

add_subdirectory(${QWR_THIRD_PARTY}/llama-jinja
  ${CMAKE_BINARY_DIR}/third_party/llama-jinja EXCLUDE_FROM_ALL)
add_subdirectory(${QWR_THIRD_PARTY}/spdlog
  ${CMAKE_BINARY_DIR}/third_party/spdlog EXCLUDE_FROM_ALL)

add_library(qwr_utf8proc STATIC ${QWR_THIRD_PARTY}/utf8proc/utf8proc.c)
target_include_directories(qwr_utf8proc PUBLIC ${QWR_THIRD_PARTY})
target_compile_definitions(qwr_utf8proc PUBLIC UTF8PROC_STATIC)

# Explicitly NO rocblas / hipblaslt / MIOpen: every GEMM is ours.
