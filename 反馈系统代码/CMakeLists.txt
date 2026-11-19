cmake_minimum_required(VERSION 3.22.0)
set(project_name FeedbackSystem)
project(${project_name} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

#收集各模块的源文件，新增源文件后自动更新构建配置。
file(GLOB_RECURSE FeedbackSystem_src CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
)

add_executable(${project_name} main.cpp ${FeedbackSystem_src})

target_include_directories(${project_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(${project_name} PRIVATE Threads::Threads)
