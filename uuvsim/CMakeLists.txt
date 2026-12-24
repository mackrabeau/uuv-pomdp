cmake_minimum_required(VERSION 3.20)
project(uuvsim LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(UUV_BUILD_VIEWER "Build the raylib viewer (uuv_viz)" ON)
option(UUV_BUILD_TESTS  "Build the C++ tests (uuv_tests)" ON)
option(UUV_BUILD_PYTHON "Build the Python module (normally via pip install)" OFF)

if(SKBUILD)  # building through `pip install` (scikit-build-core)
  set(UUV_BUILD_VIEWER OFF)
  set(UUV_BUILD_TESTS OFF)
  set(UUV_BUILD_PYTHON ON)
endif()

# ---------------------------------------------------------------- core
add_library(uuvcore STATIC
  core/src/model.cpp
  core/src/magnetometer.cpp
  core/src/belief.cpp
  core/src/policy.cpp
  core/src/baselines.cpp
  core/src/receding_horizon.cpp
  core/src/mcts.cpp
  core/src/destination.cpp
  core/src/abstract.cpp
  core/src/episode.cpp
  core/src/snapshot.cpp
  core/src/gospa.cpp
  core/src/evaluator.cpp)
target_include_directories(uuvcore PUBLIC core/include)
set_target_properties(uuvcore PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
target_link_libraries(uuvcore PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(uuvcore PRIVATE /W3 /permissive- /utf-8)
else()
  target_compile_options(uuvcore PRIVATE -Wall -Wextra)
endif()

# ---------------------------------------------------------------- tests
if(UUV_BUILD_TESTS)
  enable_testing()
  add_executable(uuv_tests tests/test_core.cpp)
  target_link_libraries(uuv_tests PRIVATE uuvcore)
  add_test(NAME uuv_tests COMMAND uuv_tests)
  add_executable(uuv_bench tests/bench.cpp)
  target_link_libraries(uuv_bench PRIVATE uuvcore)
  add_executable(uuv_hashes tests/hashes.cpp)
  target_link_libraries(uuv_hashes PRIVATE uuvcore)
endif()

# ---------------------------------------------------------------- viewer
if(UUV_BUILD_VIEWER)
  include(FetchContent)
  set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(raylib
    GIT_REPOSITORY https://github.com/raysan5/raylib.git
    GIT_TAG 5.5
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(raylib)
  add_executable(uuv_viz viewer/main.cpp)
  target_link_libraries(uuv_viz PRIVATE uuvcore raylib)
  if(APPLE)
    target_link_libraries(uuv_viz PRIVATE "-framework IOKit" "-framework Cocoa" "-framework OpenGL")
  endif()
endif()

# ---------------------------------------------------------------- python
if(UUV_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE uuvcore)
  if(SKBUILD)
    install(TARGETS _core DESTINATION uuvsim)
  else()
    # dev build: drop the module next to the pure-Python package
    set_target_properties(_core PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/uuvsim
      LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/python/uuvsim)
  endif()
endif()
