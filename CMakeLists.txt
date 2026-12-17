cmake_minimum_required(VERSION 3.20)
project(odinTorch LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Torch REQUIRED)

add_library(odintorch SHARED
  bridge/src/odintorch.cpp
)
target_include_directories(odintorch
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/bridge/include
)
target_compile_options(odintorch PRIVATE ${TORCH_CXX_FLAGS} -Wall -Wextra)
target_link_libraries(odintorch PRIVATE ${TORCH_LIBRARIES})

# LibTorch shared libraries live next to each other in a normal LibTorch
# distribution. Set an explicit build-tree RPATH so the bridge can be loaded
# without requiring LD_LIBRARY_PATH during development.
set_target_properties(odintorch PROPERTIES
  BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
  INSTALL_RPATH "$ORIGIN;${TORCH_INSTALL_PREFIX}/lib"
)

add_executable(odintorch_c_smoke bridge/tests/smoke.c)
target_link_libraries(odintorch_c_smoke PRIVATE odintorch)
set_target_properties(odintorch_c_smoke PROPERTIES
  BUILD_RPATH "$ORIGIN;${TORCH_INSTALL_PREFIX}/lib"
)

enable_testing()
add_test(NAME c_abi_smoke COMMAND odintorch_c_smoke)

add_executable(odintorch_finite_comparison bridge/tests/finite_comparison.c)
target_link_libraries(odintorch_finite_comparison PRIVATE odintorch m)
add_test(NAME c_finite_comparison COMMAND odintorch_finite_comparison)
