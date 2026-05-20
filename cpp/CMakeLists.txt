cmake_minimum_required(VERSION 3.20)
project(auction_propgator CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(auction_propgator
    src/main.cpp
    src/bitmask.cpp
    src/solver.cpp
    src/db_types.cpp
)

target_include_directories(auction_propgator PRIVATE include)
