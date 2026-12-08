#TensorRT为可选后端；工作区安装存在时自动启用，原FFT和OpenVINO后端仍可使用。
set(SMF_TENSORRT_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/tensorrt-venv/bin/python" CACHE FILEPATH "TensorRT Python")
set(SMF_TENSORRT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/deps/tensorrt/include" CACHE PATH "TensorRT C++ headers")
set(_tensorrt_available OFF)
if(EXISTS "${SMF_TENSORRT_PYTHON}" AND EXISTS "${SMF_TENSORRT_INCLUDE}/NvInferRuntime.h")
    execute_process(COMMAND "${SMF_TENSORRT_PYTHON}" -c
        "import sysconfig,tensorrt; print(sysconfig.get_path('platlib'))"
        RESULT_VARIABLE _tensorrt_import_status OUTPUT_VARIABLE _tensorrt_site OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(_tensorrt_import_status EQUAL 0)
        set(_tensorrt_available ON)
    endif()
endif()
option(SMF_ENABLE_TENSORRT "Build the TensorRT SMF backend" ${_tensorrt_available})

if(SMF_ENABLE_TENSORRT)
    if(NOT _tensorrt_available)
        message(FATAL_ERROR "TensorRT依赖未准备，请运行tools/smf_tensorrt/install_dependencies.py")
    endif()
    set(SMF_TENSORRT_LIBRARY_DIRS "${_tensorrt_site}/tensorrt_libs")
    file(GLOB _nvidia_lib_dirs "${_tensorrt_site}/nvidia/*/lib")
    list(APPEND SMF_TENSORRT_LIBRARY_DIRS ${_nvidia_lib_dirs})
    find_library(SMF_NVINFER NAMES nvinfer libnvinfer.so.11 PATHS ${SMF_TENSORRT_LIBRARY_DIRS} REQUIRED NO_DEFAULT_PATH)
    find_library(SMF_NVINFER_PLUGIN NAMES nvinfer_plugin libnvinfer_plugin.so.11 PATHS ${SMF_TENSORRT_LIBRARY_DIRS} REQUIRED NO_DEFAULT_PATH)
    find_library(SMF_CUDART NAMES cudart libcudart.so.12 PATHS ${SMF_TENSORRT_LIBRARY_DIRS} REQUIRED NO_DEFAULT_PATH)
    find_path(SMF_CUDA_INCLUDE cuda_runtime_api.h PATHS "${_tensorrt_site}/nvidia/cuda_runtime/include" REQUIRED NO_DEFAULT_PATH)
    find_path(SMF_CUDA_CRT_INCLUDE crt/host_defines.h PATHS "${_tensorrt_site}/nvidia/cuda_nvcc/include" REQUIRED NO_DEFAULT_PATH)
    message(STATUS "SMF TensorRT backend enabled: ${SMF_NVINFER}")
endif()
