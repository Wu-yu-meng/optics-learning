cmake_minimum_required(VERSION 3.22.0)
set(project_name AutomaticModeLocked)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core highgui imgproc)
find_package(Threads REQUIRED)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_program(SMF_EXPORT_PYTHON NAMES python3 HINTS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/smf-export-venv/bin" REQUIRED)
include(tools/smf_tensorrt/TensorRT.cmake)

file(GLOB_RECURSE AutomaticModeLocked_src CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/*.c)
if(NOT SMF_ENABLE_TENSORRT)
    list(FILTER AutomaticModeLocked_src EXCLUDE REGEX "/SMFTensorRT.cpp$")
endif()

add_library(${project_name}_lib SHARED ${AutomaticModeLocked_src})
target_compile_definitions(${project_name}_lib PRIVATE
    SMF_EXPORT_PYTHON="${SMF_EXPORT_PYTHON}"
    SMF_EXPORT_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tools/smf_openvino/export_smf.py")

target_include_directories(${project_name}_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(${project_name}_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})


target_link_libraries(${project_name}_lib PUBLIC Eigen3::Eigen)
target_link_libraries(${project_name}_lib PUBLIC config_loader_lib opencv_core)
target_link_libraries(${project_name}_lib PRIVATE opencv_imgproc opencv_highgui Threads::Threads)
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

add_executable(${project_name} main.cpp)
target_link_libraries(${project_name} PRIVATE
    ${project_name}_lib
    opencv_highgui
    Threads::Threads
)

#单根SMF的纯仿真数值和耗时比较，不连接实验设备。
add_executable(SMFBenchmark tools/smf_openvino/benchmark.cpp)
target_link_libraries(SMFBenchmark PRIVATE ${project_name}_lib)

add_executable(CavityBenchmark tools/smf_openvino/cavity_benchmark.cpp)
target_link_libraries(CavityBenchmark PRIVATE ${project_name}_lib)

#CPU EDF优化前后的固定随机种子对照，不运行SMF或实验设备。
add_executable(EDFBenchmark tools/edf_cpu/benchmark.cpp tools/edf_cpu/EDFReference.cpp)
target_link_libraries(EDFBenchmark PRIVATE ${project_name}_lib)

if(SMF_ENABLE_TENSORRT)
    add_executable(SMFTensorRTBenchmark tools/smf_tensorrt/benchmark.cpp)
    target_link_libraries(SMFTensorRTBenchmark PRIVATE ${project_name}_lib)
endif()
