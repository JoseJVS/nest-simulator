/*
 *  cuda_error.h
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

#ifndef CUDA_ERROR_H
#define CUDA_ERROR_H

// C++ includes:
#include <source_location>
#include <stdexcept>
#include <string_view>

// CUDA includes:
#include <cuda_runtime_api.h>

namespace nest
{
namespace gpu
{

/**
 * Exception thrown when a CUDA runtime call fails.
 *
 * The message names the CUDA error, the operation that failed and the source location of
 * the check. The GPU core includes no NEST kernel headers, so this class derives from
 * std::runtime_error; PyNEST raises it as RuntimeError.
 */
class CUDAError : public std::runtime_error
{
public:
  /**
   * Create the exception.
   *
   * @param code       The CUDA error code.
   * @param operation  What was attempted, for example "cudaMalloc of 4096 bytes".
   * @param location   Source location of the check that failed.
   */
  CUDAError( cudaError_t code, std::string_view operation, const std::source_location& location );

  /**
   * The CUDA error code.
   */
  cudaError_t
  code() const noexcept
  {
    return code_;
  }

private:
  cudaError_t code_;  //!< The CUDA error code.
};

/**
 * Throw CUDAError for a failed CUDA call.
 *
 * Clears the runtime's last-error state first, so that the error is reported only once.
 *
 * @param code       The CUDA error code, not cudaSuccess.
 * @param operation  What was attempted.
 * @param location   Source location of the check.
 * @throws CUDAError always.
 */
[[noreturn]] void
throw_cuda_error( cudaError_t code, std::string_view operation, const std::source_location& location );

/**
 * Check the result of a CUDA runtime call.
 *
 * Use it on every CUDA call whose failure is an error, including kernel launches through
 * launch_kernel(). The source location of the caller is recorded by default.
 *
 * @param code       Return value of the CUDA call.
 * @param operation  What was attempted, for the error message.
 * @param location   Source location of the check (default: the caller).
 * @throws CUDAError if code is not cudaSuccess.
 */
inline void
check_cuda( const cudaError_t code,
  const std::string_view operation = {},
  const std::source_location& location = std::source_location::current() )
{
  if ( code != cudaSuccess )
  {
    throw_cuda_error( code, operation, location );
  }
}

/**
 * Check the runtime's last-error state without waiting for the device.
 *
 * Reads the last error with cudaPeekAtLastError, which replaces NEST GPU's
 * gpuErrchk( cudaPeekAtLastError() ). Use it after calls that launch kernels without
 * returning a status, for example library algorithms, or after a series of launches.
 * Errors of kernels that are still running are not seen; see synchronize_device().
 *
 * @param operation  The work checked, for the error message.
 * @param location   Source location of the check (default: the caller).
 * @throws CUDAError if an error is pending; the error state is then cleared.
 */
inline void
check_last_error( const std::string_view operation = {},
  const std::source_location& location = std::source_location::current() )
{
  check_cuda( cudaPeekAtLastError(), operation, location );
}

/**
 * Wait for all work on the current device and check for errors.
 *
 * Kernels run asynchronously, so errors that occur while a kernel runs are reported by the
 * next synchronizing call. For debugging, the environment variable CUDA_LAUNCH_BLOCKING=1
 * makes every launch synchronous, so that errors are reported at the launch.
 *
 * @param operation  The work waited for, for the error message.
 * @param location   Source location of the check (default: the caller).
 * @throws CUDAError if the device reports an error.
 */
inline void
synchronize_device( const std::string_view operation = {},
  const std::source_location& location = std::source_location::current() )
{
  check_cuda( cudaDeviceSynchronize(), operation, location );
}

}  // namespace gpu
}  // namespace nest

#endif /* #ifndef CUDA_ERROR_H */
