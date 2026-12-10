cmake_minimum_required(VERSION 3.22.0)
set(project_name PulseFFT)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

file(GLOB_RECURSE PulseFFT_src ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/*.c)

add_library(${project_name}_lib SHARED ${PulseFFT_src})
target_include_directories(${project_name}_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(${project_name}_lib PUBLIC time_lib)


#演示程序按需构建，日常调试时不加入启动目标列表。
option(OPTICS_BUILD_EXAMPLES "Build the pulse and FFT examples" OFF)
if(OPTICS_BUILD_EXAMPLES)
    add_executable(Pluse pluse.cpp)
    target_link_libraries(Pluse PRIVATE
        ${project_name}_lib
        img_viz_lib
        foxglove_viz
    )

    add_executable(FFT fft.cpp)
    target_link_libraries(FFT PRIVATE
        ${project_name}_lib
        img_viz_lib
        foxglove_viz
    )
endif()
