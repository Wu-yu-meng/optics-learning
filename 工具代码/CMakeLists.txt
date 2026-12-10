cmake_minimum_required(VERSION 3.22.0)
project(OpticalTools LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(示波器数据采集)
add_subdirectory(采集数据分析)
