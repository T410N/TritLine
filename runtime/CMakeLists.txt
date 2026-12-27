cmake_minimum_required(VERSION 3.16)
project(tritline_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(
    -O3
    -mavx2
    -mfma
    -pthread
    -Wall
    -Wextra
    -Wno-unused-parameter
)

add_library(tritline_core STATIC
    src/trit_format.cpp
    src/hal_linux.cpp
    src/kernels_scalar.cpp
    src/kernels_avx2.cpp
    src/model.cpp
    src/tokenizer.cpp
)
target_include_directories(tritline_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tritline_core PUBLIC pthread)

add_executable(main_verify src/main_verify.cpp)
target_link_libraries(main_verify PRIVATE tritline_core)

add_executable(main_bench src/main_bench.cpp)
target_link_libraries(main_bench PRIVATE tritline_core)

add_executable(main_chat src/main_chat.cpp)
target_link_libraries(main_chat PRIVATE tritline_core)
