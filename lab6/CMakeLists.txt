cmake_minimum_required(VERSION 3.20)
project(CprE487_Lab6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LAB6_ENABLE_VNNI "Compile the explicit x86 AVX-VNNI code (CPU must support AVX-VNNI)" OFF)

set(LAB6_COMMON_SOURCES
    src/Model.cpp
    src/Quantization.cpp
    src/Utils.cpp
    src/layers/Layer.cpp
    src/layers/Convolutional.cpp
    src/layers/Dense.cpp
    src/layers/MaxPooling.cpp
    src/layers/Softmax.cpp
)

find_package(Threads REQUIRED)
add_library(lab6_core STATIC ${LAB6_COMMON_SOURCES})
target_include_directories(lab6_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(lab6_core PUBLIC Threads::Threads)

if(LAB6_ENABLE_VNNI)
    if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        message(FATAL_ERROR "LAB6_ENABLE_VNNI requires an Intel/Clang compiler that supports -mavxvnni. MSVC is supported for the portable baseline.")
    endif()
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "[xX]86_64|[aA][mM][dD]64|[iI][356]86")
        message(FATAL_ERROR "LAB6_ENABLE_VNNI is x86-only.")
    endif()
    target_compile_options(lab6_core PRIVATE -mavx2 -mavxvnni)
endif()

add_executable(lab6_inference src/ML.cpp)
target_link_libraries(lab6_inference PRIVATE lab6_core)

add_executable(lab6_layer_tests src/tests/test_layers.cpp)
target_link_libraries(lab6_layer_tests PRIVATE lab6_core)

enable_testing()
add_test(NAME layer_correctness COMMAND lab6_layer_tests)

# Always make executable programs rather than accidentally building .lib-only targets.
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT lab6_layer_tests)
