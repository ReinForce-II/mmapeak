cmake_minimum_required(VERSION 3.18)

# Select nvcc before project() enables CUDA and caches the compiler.
set(CUDAToolkit_ROOT "$ENV{CUDAToolkit_ROOT}" CACHE PATH "CUDA Toolkit installation directory")
if(CUDAToolkit_ROOT AND NOT CMAKE_CUDA_COMPILER)
    find_program(CMAKE_CUDA_COMPILER NAMES nvcc
        PATHS "${CUDAToolkit_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
endif()

project(mmapeak LANGUAGES CXX CUDA)

add_executable(mmapeak mmapeak.cu)
set_target_properties(mmapeak PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    message(STATUS "CUDA version is 13.0 or greater, adding up to sm_120f")
    set_target_properties(mmapeak PROPERTIES
        CUDA_ARCHITECTURES "75;80;86;89;90;100f;110f;120f")
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    message(STATUS "CUDA version is 12.8 or greater, adding up to sm_120a")
    set_target_properties(mmapeak PROPERTIES
        CUDA_ARCHITECTURES "75;80;86;89;90;120a")
else()
    message(STATUS "CUDA version is less than 12.8, adding up to sm_87")
    set_target_properties(mmapeak PROPERTIES
        CUDA_ARCHITECTURES "75;80;86;87")
endif()

target_compile_options(mmapeak PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O2>)

# Install the executable
install(TARGETS mmapeak
    RUNTIME DESTINATION bin)
