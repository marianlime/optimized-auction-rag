cmake_minimum_required(VERSION 3.20)
project(auction_core CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Static lib gets linked into the pybind11 shared module
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(auction_core_lib STATIC
    src/solver.cpp
)
target_include_directories(auction_core_lib PUBLIC include)

add_executable(wdp_cli src/main.cpp)
target_link_libraries(wdp_cli PRIVATE auction_core_lib)

# Optional Python module. Requires: pip install pybind11 (in the active venv)
# and the Python dev headers (e.g. sudo apt install python3-dev).
# If pybind11 was pip-installed, configure with:
#   cmake -S cpp -B build -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
find_package(pybind11 CONFIG QUIET)

if(pybind11_FOUND)
    pybind11_add_module(auction_core bindings/py_module.cpp)
    target_link_libraries(auction_core PRIVATE auction_core_lib)
    message(STATUS "pybind11 found - building auction_core Python module")
else()
    message(STATUS "pybind11 not found - skipping Python module (wdp_cli still builds)")
endif()
