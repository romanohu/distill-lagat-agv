cmake_minimum_required(VERSION 3.16)
project(lacam-oriented-planner CXX)

set(LACAM3_DIR "../lacam3")

add_subdirectory(${LACAM3_DIR}/lacam3 lacam3)
add_subdirectory(${LACAM3_DIR}/third_party/argparse argparse)

add_executable(main main.cpp)
target_compile_features(main PUBLIC cxx_std_17)
target_link_libraries(main lacam3 argparse)
