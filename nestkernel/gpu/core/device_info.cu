/*
 *  device_info.cu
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

#include "gpu/core/device_info.h"

// C++ includes:
#include <string>

// CUDA includes:
#include <cuda_runtime.h>

// Includes from nestkernel/gpu:
#include "gpu/core/cuda_error.h"
#include "gpu/core/device_buffer.h"
#include "gpu/core/device_memory_tracker.h"
#include "gpu/core/kernel_launch.cuh"

namespace nest
{
namespace gpu
{
namespace
{

__global__ void
increment( int* value )
{
  *value += 1;
}

}  // namespace


int
runtime_version()
{
  int version = 0;
  if ( cudaRuntimeGetVersion( &version ) != cudaSuccess )
  {
    return 0;
  }
  return version;
}


int
device_count()
{
  int count = 0;
  if ( cudaGetDeviceCount( &count ) != cudaSuccess )
  {
    // Clear the error, so that it is not reported by a later CUDA call.
    cudaGetLastError();
    return 0;
  }
  return count;
}


int
select_device( const size_t local_rank )
{
  int count = 0;
  check_cuda( cudaGetDeviceCount( &count ), "cudaGetDeviceCount" );
  if ( count == 0 )
  {
    check_cuda( cudaErrorNoDevice, "select_device" );
  }
  const int device = static_cast< int >( local_rank % static_cast< size_t >( count ) );
  check_cuda( cudaSetDevice( device ), "cudaSetDevice( " + std::to_string( device ) + " )" );
  return device;
}


bool
run_smoke_kernel()
{
  const int initial = 41;
  DeviceMemoryTracker tracker;
  DeviceBuffer< int > value( tracker, 1 );
  value.copy_from_host( &initial, 1 );
  check_cuda( launch_kernel( increment, 1, 1, 0, nullptr, value.data() ), "launch of increment" );
  synchronize_device( "increment" );
  int result = 0;
  value.copy_to_host( &result, 1 );
  return result == initial + 1;
}

}  // namespace gpu
}  // namespace nest
