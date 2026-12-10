cmake_minimum_required(VERSION 3.22.0)
project(WaveformAnalyzer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED)
find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)

add_executable(WaveformAnalyzer
    main.cpp
    include/WaveformPlot.hpp
    src/WaveformData.cpp
    src/WaveformPlot.cpp
    src/WaveformAnalyzer.cpp
)
set_target_properties(WaveformAnalyzer PROPERTIES AUTOMOC ON)
target_include_directories(WaveformAnalyzer PRIVATE include)
target_compile_definitions(WaveformAnalyzer PRIVATE
    ANALYZER_DEFAULT_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/../示波器数据采集/data"
)
target_link_libraries(WaveformAnalyzer PRIVATE Eigen3::Eigen Qt${QT_VERSION_MAJOR}::Widgets)
target_compile_options(WaveformAnalyzer PRIVATE -Wall -Wextra -Wpedantic)
