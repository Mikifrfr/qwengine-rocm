# src/kernels/moe -- Qwen4-35B-A3B routed-expert kernels (Q4 blueprint §3.5.3, QR3).
# Sources: moe.h, moe_quant.h, moe_tables.h, moe_dot.cuh, moe_route.cu, moe_decode.cu, moe_prefill.cu
qwr_kernel_area(moe)

# This machine's ROCm SDK (the rocm_sdk wheels) keeps the device bitcode in the _rocm_sdk_core
# package, not next to the clang that CMAKE_HIP_COMPILER points at, so clang cannot find the
# ROCm device library on its own. Point it there for this area's HIP translation units. Override
# or ignore: a global -DQWR_HIP_DEVICE_LIB_DIR / --rocm-path from the coordinator wins.
if(TARGET qwr_kernels_moe)
  get_target_property(_qwr_moe_type qwr_kernels_moe TYPE)
  if(NOT _qwr_moe_type STREQUAL "INTERFACE_LIBRARY")
    if(DEFINED QWR_HIP_DEVICE_LIB_DIR)
      target_compile_options(qwr_kernels_moe PRIVATE
        --rocm-device-lib-path=${QWR_HIP_DEVICE_LIB_DIR})
    elseif(EXISTS ${PROJECT_SOURCE_DIR}/../rocm-venv/Lib/site-packages/_rocm_sdk_core/lib/llvm/amdgcn/bitcode)
      target_compile_options(qwr_kernels_moe PRIVATE
        --rocm-device-lib-path=${PROJECT_SOURCE_DIR}/../rocm-venv/Lib/site-packages/_rocm_sdk_core/lib/llvm/amdgcn/bitcode)
    endif()
  endif()
endif()
