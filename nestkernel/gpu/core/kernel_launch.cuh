/*
 *  kernel_launch.cuh
 *
 *  This file is part of NEST.
 *
 *  Copyright (C) 2004 The NEST Initiative
 *
 *  NEST is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  NEST is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with NEST.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#ifndef KERNEL_LAUNCH_CUH
#define KERNEL_LAUNCH_CUH

// C++ includes:
#include <cstddef>
#include <tuple>
#include <utility>

// CUDA includes:
#include <cuda_runtime.h>

namespace nest
{
namespace gpu
{

/**
 * Launch a CUDA kernel.
 *
 * Kernels of the GPU backend are launched with this function instead of the triple-chevron
 * syntax, which NEST's clang-format style does not preserve. As in a chevron launch, the
 * arguments are converted to the parameter types of the kernel.
 *
 * @param kernel        The kernel.
 * @param grid          Number of blocks.
 * @param block         Number of threads per block.
 * @param shared_bytes  Dynamic shared memory per block in bytes.
 * @param stream        Stream to launch on (0 = default stream).
 * @param args          Kernel arguments.
 * @returns             The error code of the launch; cudaSuccess if the kernel was queued.
 */
template < typename... Params, typename... Args >
cudaError_t
launch_kernel( void ( *kernel )( Params... ),
  const dim3 grid,
  const dim3 block,
  const std::size_t shared_bytes,
  const cudaStream_t stream,
  Args&&... args )
{
  static_assert( sizeof...( Params ) == sizeof...( Args ), "Wrong number of kernel arguments." );
  std::tuple< Params... > params( std::forward< Args >( args )... );
  return std::apply(
    [ & ]( auto&... param )
    {
      // One extra element, so that kernels without parameters get a valid array.
      void* param_ptrs[ sizeof...( Params ) + 1 ] = { &param..., nullptr };
      return cudaLaunchKernel(
        reinterpret_cast< const void* >( kernel ), grid, block, param_ptrs, shared_bytes, stream );
    },
    params );
}

}  // namespace gpu
}  // namespace nest

#endif /* #ifndef KERNEL_LAUNCH_CUH */
