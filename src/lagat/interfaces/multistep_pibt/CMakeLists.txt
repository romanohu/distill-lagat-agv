cmake_minimum_required(VERSION 3.16)
project(multistep_pibt_interface CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(MULTISTEP_PIBT_SOURCE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../cpp_planners/multistep_pibt"
)
set(AGV_COMMON_SOURCE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../cpp_planners/agv_common"
)

add_library(multistep_pibt SHARED
  main.cpp
  ${MULTISTEP_PIBT_SOURCE_ROOT}/src/solver.cpp
  ${AGV_COMMON_SOURCE_ROOT}/src/parsing.cpp
  ${AGV_COMMON_SOURCE_ROOT}/src/transition.cpp
  ${AGV_COMMON_SOURCE_ROOT}/src/validation.cpp
  ${AGV_COMMON_SOURCE_ROOT}/src/serialization.cpp
)

target_compile_features(multistep_pibt PUBLIC cxx_std_17)
target_include_directories(multistep_pibt PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${MULTISTEP_PIBT_SOURCE_ROOT}/include
  ${AGV_COMMON_SOURCE_ROOT}/include
)
