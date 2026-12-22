# For mlx-sys 0.7.0 only. FetchContent honors the first declaration.
if(CMAKE_PROJECT_NAME STREQUAL "mlx.data" AND NOT CMAKE_TRY_COMPILE)
  include(FetchContent)
  FetchContent_Declare(mlx
    GIT_REPOSITORY https://github.com/ml-explore/mlx.git
    GIT_TAG e3bfb83227c593f289824ee011d1e13e1f44ceb7)
  set_source_files_properties(mlx/c/ops.cpp mlx/c/fast.cpp PROPERTIES
    COMPILE_OPTIONS "-include;${CMAKE_CURRENT_LIST_DIR}/mlx-0.33.h")
endif()
