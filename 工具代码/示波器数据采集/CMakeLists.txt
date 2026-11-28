find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)
find_path(LXI_INCLUDE_DIR NAMES lxi.h REQUIRED)
find_library(LXI_LIBRARY NAMES lxi REQUIRED)
find_library(TIRPC_LIBRARY NAMES tirpc REQUIRED)

add_executable(OscilloscopeRecorder
    main.cpp
    src/Oscilloscope.cpp
    src/WaveformRecorder.cpp
)

target_include_directories(OscilloscopeRecorder PRIVATE include ${LXI_INCLUDE_DIR})
target_compile_definitions(OscilloscopeRecorder PRIVATE
    RECORDER_DEFAULT_OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
target_link_libraries(OscilloscopeRecorder PRIVATE
    Threads::Threads
    Eigen3::Eigen
    Qt${QT_VERSION_MAJOR}::Widgets
    ${LXI_LIBRARY}
    ${TIRPC_LIBRARY}
)
target_compile_options(OscilloscopeRecorder PRIVATE -Wall -Wextra -Wpedantic)
