cmake_minimum_required(VERSION 3.22.0)
set(project_name AutomaticModeLocked)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core highgui imgproc)
find_package(Threads REQUIRED)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_program(SMF_EXPORT_PYTHON NAMES python3 HINTS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/smf-export-venv/bin" REQUIRED)
include(tools/smf_tensorrt/TensorRT.cmake)
include(tools/edf_tensorrt/TensorRT.cmake)

file(GLOB_RECURSE AutomaticModeLocked_src CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/*.c)
if(NOT SMF_ENABLE_TENSORRT)
    list(FILTER AutomaticModeLocked_src EXCLUDE REGEX "/SMFTensorRT.cpp$")
endif()
if(NOT EDF_ENABLE_TENSORRT)
    list(FILTER AutomaticModeLocked_src EXCLUDE REGEX "/EDFTensorRT.cpp$")
endif()

add_library(${project_name}_lib SHARED ${AutomaticModeLocked_src})
target_compile_definitions(${project_name}_lib PRIVATE
    OPTICS_RL_PYTHON="${CMAKE_CURRENT_SOURCE_DIR}/../../../build/rl-training-venv/bin/python"
    OPTICS_POLICY_WORKER="${CMAKE_CURRENT_SOURCE_DIR}/../../../强化学习训练/shell/policy_worker.py"
    SMF_EXPORT_PYTHON="${SMF_EXPORT_PYTHON}"
    SMF_EXPORT_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tools/smf_openvino/export_smf.py")

target_include_directories(${project_name}_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(${project_name}_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})


target_link_libraries(${project_name}_lib PUBLIC Eigen3::Eigen)
target_link_libraries(${project_name}_lib PUBLIC config_loader_lib opencv_core)
target_link_libraries(${project_name}_lib PRIVATE opencv_imgproc opencv_highgui Threads::Threads Boost::headers)
target_link_libraries(${project_name}_lib PUBLIC openvino::runtime)

if(SMF_ENABLE_TENSORRT)
    target_compile_definitions(${project_name}_lib PUBLIC SMF_ENABLE_TENSORRT=1)
    target_compile_definitions(${project_name}_lib PRIVATE
        SMF_TENSORRT_PYTHON="${SMF_TENSORRT_PYTHON}"
        SMF_TENSORRT_EXPORT_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tools/smf_tensorrt/export_smf.py")
    target_include_directories(${project_name}_lib SYSTEM PRIVATE "${SMF_TENSORRT_INCLUDE}" "${SMF_CUDA_INCLUDE}" "${SMF_CUDA_CRT_INCLUDE}")
    target_link_libraries(${project_name}_lib PRIVATE ${SMF_NVINFER} ${SMF_NVINFER_PLUGIN} ${SMF_CUDART})
    #运行库安装在工作区虚拟环境中，正常启动程序无需手动设置LD_LIBRARY_PATH。
    set_property(TARGET ${project_name}_lib APPEND PROPERTY BUILD_RPATH ${SMF_TENSORRT_LIBRARY_DIRS})
    target_link_options(${project_name}_lib PRIVATE "LINKER:--disable-new-dtags")
endif()

if(EDF_ENABLE_TENSORRT)
    target_compile_definitions(${project_name}_lib PUBLIC EDF_ENABLE_TENSORRT=1)
    target_compile_definitions(${project_name}_lib PRIVATE
        EDF_TENSORRT_EXPORT_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tools/edf_tensorrt/export_edf.py"
        EDF_TENSORRT_PLUGIN_PATH="${EDF_TENSORRT_PLUGIN}")
    target_link_libraries(${project_name}_lib PRIVATE edf_trt_plugin)
endif()

add_executable(${project_name} main.cpp)
target_link_libraries(${project_name} PRIVATE
    ${project_name}_lib
    opencv_highgui
    Threads::Threads
)

option(OPTICS_ENABLE_RL_PYTHON "Build the Python reinforcement learning bridge" OFF)
if(OPTICS_ENABLE_RL_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(optics_rl bindings/optics_rl.cpp)
    target_link_libraries(optics_rl PRIVATE ${project_name}_lib Threads::Threads)
    set_target_properties(optics_rl PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
endif()
