# cmake/hip.cmake -- one toolchain for C, C++ and HIP (the ROCm clang), one ABI.

# HIP device code flags. Kept as a real CMake list: "-mllvm -amdgpu-early-inline-all=true"
# must reach clang as two argv entries.
set(QWR_HIP_FLAGS
  -O3
  -fno-gpu-rdc
  -Wno-unused-command-line-argument
  -Wno-deprecated-declarations
  -Wno-unused-parameter
  -mllvm
  -amdgpu-early-inline-all=true)

# Host (C++) compile flags for the same clang.
set(QWR_CXX_FLAGS
  -O3
  -Wno-unused-command-line-argument
  -Wno-unused-parameter
  -Wno-deprecated-declarations
  -Wno-missing-field-initializers
  -Wno-unused-but-set-variable)

function(qwr_hip_target target)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${QWR_HIP_FLAGS}>)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QWR_CXX_FLAGS}>)
  set_target_properties(${target} PROPERTIES HIP_SEPARABLE_COMPILATION OFF)
endfunction()

function(qwr_cxx_target target)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QWR_CXX_FLAGS}>)
endfunction()

function(qwr_internal_includes target)
  get_target_property(_qwr_inc_type ${target} TYPE)
  if(_qwr_inc_type STREQUAL "INTERFACE_LIBRARY")
    target_include_directories(${target} INTERFACE
      ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${QWR_THIRD_PARTY})
  else()
    target_include_directories(${target} PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${QWR_THIRD_PARTY})
    # Public include root so downstream owners can include "core/...", "io/...", "serve/...".
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR}/include)
  endif()
endfunction()

# A kernel area (src/kernels/<area>) builds every .cpp/.cu it currently contains. Before the
# owner lands sources it is an INTERFACE placeholder, so `cmake` stays green in Wave 1 and the
# owner can simply drop files in (CONFIGURE_DEPENDS re-globs on the next build).
function(qwr_kernel_area area)
  file(GLOB _qwr_area_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/*/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*/*.cu)
  if(_qwr_area_sources)
    foreach(_qwr_src ${_qwr_area_sources})
      if(_qwr_src MATCHES "\\.cu$")
        set_source_files_properties("${_qwr_src}" PROPERTIES LANGUAGE HIP)
      endif()
    endforeach()
    add_library(qwr_kernels_${area} STATIC ${_qwr_area_sources})
    qwr_hip_target(qwr_kernels_${area})
    qwr_internal_includes(qwr_kernels_${area})
    target_link_libraries(qwr_kernels_${area} PUBLIC qwr_core)
  else()
    add_library(qwr_kernels_${area} INTERFACE)
    qwr_internal_includes(qwr_kernels_${area})
    message(STATUS "qwr: kernels/${area} is a Wave-1 stub (no sources yet)")
  endif()
endfunction()

# Link a target's consumers regardless of whether it is STATIC or an INTERFACE placeholder.
function(qwr_link_public target)
  get_target_property(_qwr_type ${target} TYPE)
  if(_qwr_type STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries(${target} INTERFACE ${ARGN})
  else()
    target_link_libraries(${target} PUBLIC ${ARGN})
  endif()
endfunction()

# Build a STATIC library from the listed sources that exist, or an INTERFACE placeholder when
# the directory is still a Wave-1 stub. This lets QR2..QR6 drop sources into their directory
# without editing CMake, and keeps `cmake` green before they do.
function(qwr_auto_library target)
  set(_existing "")
  foreach(src ${ARGN})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${src})
      list(APPEND _existing ${src})
    endif()
  endforeach()
  if(_existing)
    foreach(_qwr_src ${_existing})
      if(_qwr_src MATCHES "\\.cu$")
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/${_qwr_src}" PROPERTIES LANGUAGE HIP)
      endif()
    endforeach()
    add_library(${target} STATIC ${_existing})
    qwr_hip_target(${target})
    qwr_internal_includes(${target})
  else()
    add_library(${target} INTERFACE)
    qwr_internal_includes(${target})
    message(STATUS "qwr: ${target} is a Wave-1 stub (no sources yet)")
  endif()
endfunction()
