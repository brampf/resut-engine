# Native FetchContent inputs prepared by tools/native/setup.
file(SHA256 "${CMAKE_CURRENT_LIST_DIR}/inputs.lock" pins_digest)
get_filename_component(engine_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(dependency_root "${engine_root}/build/native/${pins_digest}")
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "Use prepared sources only" FORCE)

# Hosted CPU tests must be able to allocate MLX arrays without a Metal device.
if("$ENV{RESUT_CPU_ONLY}" STREQUAL "1")
  set(MLX_BUILD_METAL OFF CACHE BOOL "Build the MLX Metal backend" FORCE)
endif()

foreach(dependency IN ITEMS mlx fmt json gguflib metal_cpp)
  set(source_dir "${dependency_root}/${dependency}")
  if(NOT IS_DIRECTORY "${source_dir}")
    message(FATAL_ERROR "Missing pinned source ${source_dir}. Run ./tools/native/setup.")
  endif()
  string(TOUPPER "${dependency}" name)
  set("FETCHCONTENT_SOURCE_DIR_${name}" "${source_dir}" CACHE PATH "Pinned source" FORCE)
endforeach()

if("$ENV{RESUT_PACKAGE_BUILD}" STREQUAL "1")
  # Packages ship the Metal library beside the daemon. Keep the upstream
  # fallback outside writable directories instead of the developer cache.
  set(MLX_METAL_PATH "/usr/lib/resut-engine" CACHE STRING "Package Metal library" FORCE)
endif()
