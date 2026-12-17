# nestkernel/gpu/CMakeLists.txt
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.

# GPU backend (HAVE_GPU). The CUDA core of the backend is a static library that
# nestkernel links privately. It includes no NEST kernel headers, so it can be
# tested without the kernel (testsuite/cpptests/gpu).

set( nestgpucore_sources
  core/device_info.h core/device_info.cu
  core/kernel_launch.cuh
  core/cuda_error.h core/cuda_error.cpp
  core/device_memory_tracker.h core/device_memory_tracker.cpp
  core/device_buffer.h
)

add_library( nestgpucore STATIC ${nestgpucore_sources} )

# Separable compilation lets kernels call device functions of other translation units.
# nestkernel and the Python module are linked as C++, so nothing else would device-link
# these objects: CUDA_RESOLVE_DEVICE_SYMBOLS makes this library do the device link itself.
set_target_properties( nestgpucore PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_RESOLVE_DEVICE_SYMBOLS ON
  POSITION_INDEPENDENT_CODE ON
)

# The static CUDA runtime: the Python module then needs no libcudart at run time.
# libcudart_static is built without Intel CET notes, so GPU builds of the module lose the
# IBT/SHSTK property (see doc/developer_space/gpu_backend_build.md).
target_link_libraries( nestgpucore PUBLIC CUDA::cudart_static )

# Headers are included as "gpu/<subdirectory>/<file>".
target_include_directories( nestgpucore PUBLIC ${PROJECT_SOURCE_DIR}/nestkernel )

# NEST's optimization, warning and debug flags reach C++ compilations through
# CMAKE_CXX_FLAGS only; pass them to the host compiler of nvcc as well.
nest_resolve_flag_option( "${with-optimize}" "-O2" _gpu_optimize_flags )
nest_resolve_flag_option( "${with-warning}" "-Wall" _gpu_warning_flags )
nest_resolve_flag_option( "${with-debug}" "-g" _gpu_debug_flags )
foreach ( _flag ${_gpu_optimize_flags} ${_gpu_warning_flags} ${_gpu_debug_flags} )
  target_compile_options( nestgpucore PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_flag}>" )
endforeach ()
# With debugging enabled, device code gets debug information as well (-G); this turns off
# optimization of device code.
if ( _gpu_debug_flags )
  target_compile_options( nestgpucore PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-G>" )
endif ()
