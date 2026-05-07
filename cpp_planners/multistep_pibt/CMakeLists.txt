cmake_minimum_required(VERSION 3.16)
project(multistep_pibt CXX)

add_executable(main
  main.cpp
  src/solver.cpp
  ../agv_common/src/parsing.cpp
  ../agv_common/src/transition.cpp
  ../agv_common/src/validation.cpp
  ../agv_common/src/serialization.cpp
)

target_compile_features(main PRIVATE cxx_std_17)
target_include_directories(main PRIVATE
  include
  ../agv_common/include
)
