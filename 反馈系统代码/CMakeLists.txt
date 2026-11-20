cmake_minimum_required(VERSION 3.22.0)
set(project_name FeedbackSystem)
project(${project_name} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_path(LXI_INCLUDE_DIR NAMES lxi.h REQUIRED)
find_library(LXI_LIBRARY NAMES lxi REQUIRED)
find_library(TIRPC_LIBRARY NAMES tirpc REQUIRED)

#收集各模块的源文件，新增源文件后自动更新构建配置。
file(GLOB_RECURSE FeedbackSystem_src CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
)

add_executable(${project_name} main.cpp ${FeedbackSystem_src})

target_include_directories(${project_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${LXI_INCLUDE_DIR})
target_link_libraries(${project_name} PRIVATE Threads::Threads Eigen3::Eigen ${LXI_LIBRARY} ${TIRPC_LIBRARY})
