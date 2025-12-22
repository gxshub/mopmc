cmake_minimum_required(VERSION 3.22)

project(mopmc LANGUAGES CXX CUDA VERSION 1.0)

# ----------------------
# OSQP
# ----------------------
include(FetchContent)
FetchContent_Declare(
        osqp
        GIT_REPOSITORY https://github.com/osqp/osqp.git
        GIT_TAG        v0.6.3   # stable release
)
set(OSQP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(osqp)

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
add_subdirectory(lpSolve)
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
        lpSolve
        ${storm_INCLUDE_DIR}
)

# ----------------------
# Link libraries
# ----------------------
target_link_libraries(${PROJECT_NAME} PRIVATE
        storm
        storm-parsers
        lpsolve55      # assumes you have liblpsolve55.a in lpSolve/
        CUDA::cudart
        CUDA::cusparse
        CUDA::cublas
        osqpstatic
)

enable_testing()
