cmake_minimum_required(VERSION 3.22)
project(mopmc LANGUAGES CXX CUDA VERSION 1.0)

# ----------------------
# Language standards
# ----------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
add_compile_options(-O1)
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS};-O3)

# ----------------------
# Dependencies
# ----------------------
find_package(CUDAToolkit 12.0 EXACT REQUIRED)
find_package(storm CONFIG REQUIRED)

# ----------------------
# Subdirectories
# ----------------------
add_subdirectory(third_party/lpSolve)
add_subdirectory(src)

# ----------------------
# Executable
# ----------------------
add_executable(${PROJECT_NAME} ${Sources})

# ----------------------
# Include directories
# ----------------------
target_include_directories(${PROJECT_NAME} PRIVATE
        src
        third_party/lpSolve
        ${storm_INCLUDE_DIR}
)

# ----------------------
# Link libraries
# ----------------------
target_link_libraries(${PROJECT_NAME} PRIVATE
        storm
        storm-parsers
        lpsolve55
        CUDA::cudart
        CUDA::cusparse
        CUDA::cublas
)

enable_testing()
