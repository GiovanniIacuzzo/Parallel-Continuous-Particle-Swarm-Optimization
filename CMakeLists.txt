cmake_minimum_required(VERSION 3.20)
project(cpso_serial VERSION 0.7.4 LANGUAGES CXX)

option(CPSO_BUILD_TESTS "Build the C++ test suite" ON)
option(CPSO_ENABLE_WARNINGS "Enable strict compiler warnings" ON)

find_package(Threads REQUIRED)

add_library(cpso_serial SHARED
    cpp/src/analytic_propagator.cpp
    cpp/src/objectives.cpp
    cpp/src/optimizer.cpp
    cpp/src/asynchronous_optimizer.cpp
    cpp/src/island_optimizer.cpp
    cpp/src/topology.cpp
    cpp/src/random_stream.cpp
    cpp/src/c_api.cpp
)

target_include_directories(cpso_serial
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)
target_compile_features(cpso_serial PUBLIC cxx_std_20)
target_link_libraries(cpso_serial PRIVATE Threads::Threads)
string(TOUPPER "${CMAKE_BUILD_TYPE}" CPSO_BUILD_TYPE_UPPER)
set(CPSO_EFFECTIVE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${CPSO_BUILD_TYPE_UPPER}}")
string(REPLACE ";" " " CPSO_EFFECTIVE_CXX_FLAGS "${CPSO_EFFECTIVE_CXX_FLAGS}")
string(STRIP "${CPSO_EFFECTIVE_CXX_FLAGS}" CPSO_EFFECTIVE_CXX_FLAGS)
string(REPLACE "\\" "\\\\" CPSO_EFFECTIVE_CXX_FLAGS "${CPSO_EFFECTIVE_CXX_FLAGS}")
string(REPLACE "\"" "\\\"" CPSO_EFFECTIVE_CXX_FLAGS "${CPSO_EFFECTIVE_CXX_FLAGS}")
target_compile_definitions(cpso_serial PRIVATE
    CPSO_PROJECT_VERSION="${PROJECT_VERSION}"
    CPSO_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    CPSO_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    CPSO_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    CPSO_CXX_FLAGS="${CPSO_EFFECTIVE_CXX_FLAGS}"
    CPSO_TARGET_PROCESSOR="${CMAKE_SYSTEM_PROCESSOR}"
)
set_target_properties(cpso_serial PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

if(CPSO_ENABLE_WARNINGS)
    if(MSVC)
        target_compile_options(cpso_serial PRIVATE /W4 /permissive-)
    else()
        target_compile_options(cpso_serial PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
endif()

if(CPSO_BUILD_TESTS)
    enable_testing()
    add_executable(cpso_cpp_tests cpp/tests/test_cpso.cpp)
    target_link_libraries(cpso_cpp_tests PRIVATE cpso_serial)
    target_compile_features(cpso_cpp_tests PRIVATE cxx_std_20)
    add_test(NAME cpso_cpp_tests COMMAND cpso_cpp_tests)
    add_executable(cpso_inverse_benchmark_tests tests/test_inverse.cpp)
    target_include_directories(cpso_inverse_benchmark_tests PRIVATE cpp/include)
    target_compile_features(cpso_inverse_benchmark_tests PRIVATE cxx_std_20)
    add_test(NAME cpso_inverse_benchmark_tests COMMAND cpso_inverse_benchmark_tests)
    add_executable(cpso_threadpool_chunk_tests tests/test_pool.cpp)
    target_include_directories(cpso_threadpool_chunk_tests PRIVATE cpp/include)
    target_compile_features(cpso_threadpool_chunk_tests PRIVATE cxx_std_20)
    target_link_libraries(cpso_threadpool_chunk_tests PRIVATE Threads::Threads)
    add_test(NAME cpso_threadpool_chunk1 COMMAND cpso_threadpool_chunk_tests)
    add_test(NAME cpso_threadpool_chunk8 COMMAND cpso_threadpool_chunk_tests)
    set_tests_properties(cpso_threadpool_chunk8 PROPERTIES ENVIRONMENT "CPSO_THREADPOOL_CHUNK=8")
endif()

# These two small test executables use assert(), including in Release builds.
if(CPSO_BUILD_TESTS)
    foreach(target cpso_inverse_benchmark_tests cpso_threadpool_chunk_tests)
        if(MSVC)
            target_compile_options(${target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${target} PRIVATE -UNDEBUG)
        endif()
    endforeach()
endif()

# Same workspace allocation and Linux affinity policy across all native solvers.
target_compile_definitions(cpso_serial PRIVATE CPSO_STUDY2 CPSO_LIGHT_TIMING)
foreach(tool scaling profile)
    add_executable(${tool} cpp/src/native.cpp cpp/src/optimizer.cpp
        cpp/src/analytic_propagator.cpp cpp/src/topology.cpp cpp/src/random_stream.cpp)
    target_compile_features(${tool} PRIVATE cxx_std_20)
    target_include_directories(${tool} PRIVATE cpp/include)
    target_link_libraries(${tool} PRIVATE Threads::Threads)
    target_compile_definitions(${tool} PRIVATE CPSO_STUDY2)
endforeach()
target_compile_definitions(scaling PRIVATE CPSO_LIGHT_TIMING)
target_compile_definitions(profile PRIVATE CPSO_WORKER_STATS)
add_executable(convergence cpp/src/convergence.cpp)
target_compile_features(convergence PRIVATE cxx_std_20)
target_include_directories(convergence PRIVATE cpp/include)
foreach(tool cpso_serial scaling profile convergence)
    target_compile_options(${tool} PRIVATE -ffp-contract=off)
endforeach()
file(WRITE "${CMAKE_BINARY_DIR}/compiler.txt" "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CPSO_EFFECTIVE_CXX_FLAGS} -ffp-contract=off")
target_sources(cpso_serial PRIVATE cpp/baselines/inverse.cpp)

# The same dispatcher is used by scaling, profiling, selection and competitors.
option(CPSO_BULK "Publish one shared phase to the persistent worker pool" OFF)
if(CPSO_BULK)
    foreach(target cpso_serial scaling profile cpso_threadpool_chunk_tests)
        if(TARGET ${target})
            target_compile_definitions(${target} PRIVATE CPSO_BULK)
        endif()
    endforeach()
endif()
if(CPSO_BUILD_TESTS)
    target_compile_definitions(cpso_threadpool_chunk_tests PRIVATE CPSO_STUDY2)
    add_test(NAME pool_static COMMAND cpso_threadpool_chunk_tests)
    set_tests_properties(pool_static PROPERTIES ENVIRONMENT "CPSO_STATIC=1")
endif()
file(APPEND "${CMAKE_BINARY_DIR}/compiler.txt" " bulk=${CPSO_BULK}")
