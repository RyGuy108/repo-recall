cmake_minimum_required(VERSION 3.20)

project(
  RepoRecall
  VERSION 1.0.0
  DESCRIPTION "Low-latency hybrid retrieval for software incidents and fixes"
  LANGUAGES CXX
)

find_package(Threads REQUIRED)

option(REPORECALL_BUILD_TESTS "Build the native test suite" ON)
option(REPORECALL_BUILD_SERVICE_TESTS "Enable socket-based service integration tests" OFF)
option(REPORECALL_ENABLE_SANITIZERS "Enable address and undefined-behavior sanitizers" OFF)
option(REPORECALL_ENABLE_HNSW "Enable the optional hnswlib backend" OFF)
option(REPORECALL_ENABLE_ONNX "Enable ONNX Runtime learned query embeddings" OFF)
option(REPORECALL_ENABLE_GRPC "Enable the Protocol Buffers/gRPC transport" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to an extracted ONNX Runtime C/C++ release")
set(REPORECALL_GRPC_SOURCE "" CACHE PATH "Optional path to a pinned gRPC source checkout")
set(REPORECALL_HNSW_SOURCE "" CACHE PATH "Optional path to a pinned hnswlib source checkout")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(
  reporecall_core
  src/binary_io.cpp
  src/bm25.cpp
  src/corpus.cpp
  src/dense_index.cpp
  src/evaluator.cpp
  src/hybrid.cpp
  src/grpc_service.cpp
  src/hnsw_index.cpp
  src/query_encoder.cpp
  src/search_service.cpp
  src/service.cpp
  src/tokenizer.cpp
  src/types.cpp
  src/snapshot.cpp
)
target_include_directories(reporecall_core PUBLIC include)
target_link_libraries(reporecall_core PUBLIC Threads::Threads)

if(REPORECALL_ENABLE_GRPC)
  if(REPORECALL_GRPC_SOURCE)
    set(gRPC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(gRPC_INSTALL OFF CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_CPP_PLUGIN ON CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_CSHARP_PLUGIN OFF CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_NODE_PLUGIN OFF CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_OBJECTIVE_C_PLUGIN OFF CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_PHP_PLUGIN OFF CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_PYTHON_PLUGIN OFF CACHE BOOL "" FORCE)
    set(gRPC_BUILD_GRPC_RUBY_PLUGIN OFF CACHE BOOL "" FORCE)
    set(protobuf_INSTALL OFF CACHE BOOL "" FORCE)
    set(ABSL_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(utf8_range_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(utf8_range_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${REPORECALL_GRPC_SOURCE}" third_party/grpc EXCLUDE_FROM_ALL)
    set(REPORECALL_GRPCPP_TARGET grpc++)
    set(REPORECALL_GRPC_PLUGIN_TARGET grpc_cpp_plugin)
  else()
    find_package(Protobuf CONFIG REQUIRED)
    find_package(gRPC CONFIG REQUIRED)
    set(REPORECALL_GRPCPP_TARGET gRPC::grpc++)
    set(REPORECALL_GRPC_PLUGIN_TARGET gRPC::grpc_cpp_plugin)
  endif()
  set(REPORECALL_PROTO "${CMAKE_CURRENT_SOURCE_DIR}/proto/reporecall.proto")
  set(REPORECALL_PROTO_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(MAKE_DIRECTORY "${REPORECALL_PROTO_OUTPUT}")
  add_custom_command(
    OUTPUT
      "${REPORECALL_PROTO_OUTPUT}/reporecall.pb.cc"
      "${REPORECALL_PROTO_OUTPUT}/reporecall.pb.h"
      "${REPORECALL_PROTO_OUTPUT}/reporecall.grpc.pb.cc"
      "${REPORECALL_PROTO_OUTPUT}/reporecall.grpc.pb.h"
    COMMAND
      $<TARGET_FILE:protobuf::protoc>
      "--proto_path=${CMAKE_CURRENT_SOURCE_DIR}/proto"
      "--cpp_out=${REPORECALL_PROTO_OUTPUT}"
      "--grpc_out=${REPORECALL_PROTO_OUTPUT}"
      --plugin=protoc-gen-grpc=$<TARGET_FILE:${REPORECALL_GRPC_PLUGIN_TARGET}>
      "${REPORECALL_PROTO}"
    DEPENDS "${REPORECALL_PROTO}"
    VERBATIM
  )
  add_library(
    reporecall_proto
    "${REPORECALL_PROTO_OUTPUT}/reporecall.pb.cc"
    "${REPORECALL_PROTO_OUTPUT}/reporecall.grpc.pb.cc"
  )
  target_include_directories(reporecall_proto PUBLIC "${REPORECALL_PROTO_OUTPUT}")
  target_link_libraries(
    reporecall_proto
    PUBLIC protobuf::libprotobuf ${REPORECALL_GRPCPP_TARGET}
  )
  target_link_libraries(reporecall_core PUBLIC reporecall_proto)
  target_include_directories(reporecall_core SYSTEM PRIVATE "${REPORECALL_PROTO_OUTPUT}")
  if(REPORECALL_GRPC_SOURCE)
    target_include_directories(
      reporecall_core
      SYSTEM PRIVATE
        "${REPORECALL_GRPC_SOURCE}/include"
        "${REPORECALL_GRPC_SOURCE}/third_party/abseil-cpp"
        "${REPORECALL_GRPC_SOURCE}/third_party/protobuf/src"
    )
  endif()
  target_compile_definitions(reporecall_core PUBLIC REPORECALL_WITH_GRPC=1)
endif()

if(REPORECALL_ENABLE_ONNX)
  if(NOT ONNXRUNTIME_ROOT)
    message(FATAL_ERROR "REPORECALL_ENABLE_ONNX requires -DONNXRUNTIME_ROOT=PATH")
  endif()
  find_path(
    ONNXRUNTIME_INCLUDE_DIR
    onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include"
    NO_DEFAULT_PATH
    REQUIRED
  )
  find_library(
    ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib"
    NO_DEFAULT_PATH
    REQUIRED
  )
  target_include_directories(reporecall_core SYSTEM PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
  target_link_libraries(reporecall_core PUBLIC "${ONNXRUNTIME_LIBRARY}")
  target_compile_definitions(reporecall_core PUBLIC REPORECALL_WITH_ONNXRUNTIME=1)
  set_target_properties(
    reporecall_core
    PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  )
endif()

if(REPORECALL_ENABLE_HNSW)
  if(REPORECALL_HNSW_SOURCE)
    if(NOT EXISTS "${REPORECALL_HNSW_SOURCE}/hnswlib/hnswlib.h")
      message(FATAL_ERROR "REPORECALL_HNSW_SOURCE does not contain hnswlib/hnswlib.h")
    endif()
    target_include_directories(reporecall_core SYSTEM PUBLIC "${REPORECALL_HNSW_SOURCE}")
  else()
    include(FetchContent)
    FetchContent_Declare(
      hnswlib
      GIT_REPOSITORY https://github.com/nmslib/hnswlib.git
      GIT_TAG v0.9.0
      GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(hnswlib)
    target_include_directories(reporecall_core SYSTEM PUBLIC ${hnswlib_SOURCE_DIR})
  endif()
  target_compile_definitions(reporecall_core PUBLIC REPORECALL_WITH_HNSWLIB=1)
endif()

if(MSVC)
  target_compile_options(reporecall_core PRIVATE /W4 /permissive-)
else()
  target_compile_options(reporecall_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(REPORECALL_ENABLE_SANITIZERS AND NOT MSVC)
  target_compile_options(reporecall_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(reporecall_core PUBLIC -fsanitize=address,undefined)
endif()

add_executable(reporecall src/main.cpp)
target_link_libraries(reporecall PRIVATE reporecall_core)
install(TARGETS reporecall RUNTIME DESTINATION bin)

if(REPORECALL_BUILD_TESTS)
  enable_testing()
  add_executable(reporecall_tests tests/cpp/test_main.cpp)
  target_link_libraries(reporecall_tests PRIVATE reporecall_core)
  add_test(NAME reporecall_tests COMMAND reporecall_tests)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    set(REPORECALL_TEST_ENV REPORECALL_BINARY=$<TARGET_FILE:reporecall>)
    if(REPORECALL_BUILD_SERVICE_TESTS)
      list(APPEND REPORECALL_TEST_ENV REPORECALL_RUN_SERVICE_TESTS=1)
    endif()
    add_test(
      NAME reporecall_python_tests
      COMMAND
        ${CMAKE_COMMAND} -E env
        ${REPORECALL_TEST_ENV}
        ${Python3_EXECUTABLE} -m unittest discover -s tests/python -p test_*.py
    )
    set_tests_properties(reporecall_python_tests PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endif()
endif()
