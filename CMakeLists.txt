cmake_minimum_required(VERSION 3.24)

project(Usul VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 1. Find all vcpkg packages (including Dawn)
find_package(OpenBLAS CONFIG REQUIRED)
find_package(xtensor CONFIG REQUIRED)
find_package(xtensor-blas CONFIG REQUIRED)
find_package(Dawn CONFIG REQUIRED)


include(FetchContent)
FetchContent_Declare(
    gpu_cpp
    GIT_REPOSITORY https://github.com/AnswerDotAI/gpu.cpp.git
    GIT_TAG        main
    SOURCE_SUBDIR  non_existent_dir
)
FetchContent_MakeAvailable(gpu_cpp)


# Create executable
add_executable(
    Usul
    src/main.cpp
    src/neural/tensor.cpp
    src/neural/node.cpp
    src/neural/computegraph.cpp
    src/math/activation.cpp
    src/math/loss.cpp
    src/neural/tensor/addition.cpp
    src/neural/tensor/elementwise.cpp
    src/neural/tensor/subtraction.cpp
    src/gpu/gpu.cpp
    src/neural/layers/Conv2D.cpp
)

target_link_libraries(Usul PRIVATE OpenBLAS::OpenBLAS)

# Link dependencies
target_link_libraries(
    Usul
    PRIVATE
        OpenBLAS::OpenBLAS
        xtensor
        xtensor-blas
        dawn::webgpu_dawn

)

# Project headers
target_include_directories(
    Usul
    PRIVATE
        include
        ${gpu_cpp_SOURCE_DIR}

)