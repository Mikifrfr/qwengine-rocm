# src/kernels/moe -- Qwen4-35B-A3B routed-expert kernels.
# Sources: moe.h, moe_quant.h, moe_tables.h, moe_dot.cuh, moe_route.cu, moe_decode.cu, moe_prefill.cu
qwr_kernel_area(moe)

# The ROCm Python wheel layout keeps the device bitcode in the sibling _rocm_sdk_core
# package rather than next to the clang binary, so clang cannot find it on its own.
# QWR_HIP_DEVICE_LIB_DIR (set by cmake/Dependencies.cmake or by the user) wins; otherwise
# resolve it from QWR_ROCM_SDK, then from a development tree next to this repository.
if(TARGET qwr_kernels_moe)
  get_target_property(_qwr_moe_type qwr_kernels_moe TYPE)
  if(NOT _qwr_moe_type STREQUAL "INTERFACE_LIBRARY")
    if(DEFINED QWR_HIP_DEVICE_LIB_DIR)
      target_compile_options(qwr_kernels_moe PRIVATE
        --rocm-device-lib-path=${QWR_HIP_DEVICE_LIB_DIR})
    elseif(DEFINED ENV{QWR_ROCM_SDK})
      get_filename_component(_qwr_sdk_parent "$ENV{QWR_ROCM_SDK}" DIRECTORY)
      if(EXISTS "${_qwr_sdk_parent}/_rocm_sdk_core/lib/llvm/amdgcn/bitcode")
        target_compile_options(qwr_kernels_moe PRIVATE
          --rocm-device-lib-path=${_qwr_sdk_parent}/_rocm_sdk_core/lib/llvm/amdgcn/bitcode)
      endif()
    elseif(EXISTS ${PROJECT_SOURCE_DIR}/../rocm-venv/Lib/site-packages/_rocm_sdk_core/lib/llvm/amdgcn/bitcode)
      target_compile_options(qwr_kernels_moe PRIVATE
        --rocm-device-lib-path=${PROJECT_SOURCE_DIR}/../rocm-venv/Lib/site-packages/_rocm_sdk_core/lib/llvm/amdgcn/bitcode)
    endif()
  endif()
endif()
