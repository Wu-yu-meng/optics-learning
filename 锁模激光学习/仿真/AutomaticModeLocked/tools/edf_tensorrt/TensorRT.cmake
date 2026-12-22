# EDF 使用独立的 TensorRT 引擎和缓冲区，CUDA 编译只用于时序增益插件。
set(EDF_CUDA_TOOLKIT "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/deps/edf-cuda/toolkit" CACHE PATH "EDF CUDA compiler toolkit")
set(_edf_available OFF)
if(SMF_ENABLE_TENSORRT AND EXISTS "${EDF_CUDA_TOOLKIT}/bin/nvcc")
    set(_edf_available ON)
endif()
option(EDF_ENABLE_TENSORRT "Build the TensorRT EDF backend" ${_edf_available})
if(EDF_ENABLE_TENSORRT)
    if(NOT _edf_available)
        message(FATAL_ERROR "请先运行 tools/edf_tensorrt/install_dependencies.py")
    endif()
    find_path(EDF_CUFFT_INCLUDE cufft.h PATHS "${_tensorrt_site}/nvidia/cufft/include" REQUIRED NO_DEFAULT_PATH)
    find_library(EDF_CUFFT NAMES libcuFFT.so libcufft.so.11 PATHS ${SMF_TENSORRT_LIBRARY_DIRS} REQUIRED NO_DEFAULT_PATH)
    set(EDF_TENSORRT_PLUGIN "${CMAKE_CURRENT_BINARY_DIR}/libedf_trt_plugin.so")
    set(_edf_rpath "${CMAKE_CURRENT_BINARY_DIR}")
    foreach(_directory IN LISTS SMF_TENSORRT_LIBRARY_DIRS)
        string(APPEND _edf_rpath ":${_directory}")
    endforeach()
    add_custom_command(OUTPUT "${EDF_TENSORRT_PLUGIN}"
        COMMAND "${EDF_CUDA_TOOLKIT}/bin/nvcc" --shared --std=c++17 --cudart none
            -Xcompiler=-fPIC -Xcompiler=-pthread -Xcompiler=-O3
            -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_89,code=compute_89
            "-I${SMF_TENSORRT_INCLUDE}" "-I${EDF_CUFFT_INCLUDE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/edf_tensorrt/edf_plugin.cu"
            "-Xlinker=${SMF_NVINFER}" "-Xlinker=${SMF_CUDART}" "-Xlinker=${EDF_CUFFT}"
            "-Xlinker=-rpath,${_edf_rpath}" -o "${EDF_TENSORRT_PLUGIN}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/edf_tensorrt/edf_plugin.cu" VERBATIM)
    add_custom_target(edf_trt_plugin_build DEPENDS "${EDF_TENSORRT_PLUGIN}")
    add_library(edf_trt_plugin SHARED IMPORTED GLOBAL)
    set_target_properties(edf_trt_plugin PROPERTIES IMPORTED_LOCATION "${EDF_TENSORRT_PLUGIN}")
    add_dependencies(edf_trt_plugin edf_trt_plugin_build)
endif()
