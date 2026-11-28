cmake_minimum_required(VERSION 3.22.0)
project(Optics LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

#默认使用可调试的构建配置，仍允许在CMake或编辑器中切换
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

#统一保存可执行程序和库，子项目单独构建时不受影响
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

#按已有父级入口引入，避免重复添加其内部的公共库和程序
add_subdirectory("反馈系统代码")
add_subdirectory("锁模激光学习/仿真")
add_subdirectory("工具代码")
