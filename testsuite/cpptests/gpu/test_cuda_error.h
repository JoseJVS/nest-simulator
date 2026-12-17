/*
 *  test_cuda_error.h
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

#ifndef TEST_CUDA_ERROR_H
#define TEST_CUDA_ERROR_H

// C++ includes:
#include <string>

#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

// CUDA includes:
#include <cuda_runtime_api.h>

// Includes from nestkernel/gpu:
#include "gpu/core/cuda_error.h"

// Includes from cpptests/gpu:
#include "gpu_preconditions.h"

BOOST_AUTO_TEST_SUITE( test_cuda_error )

//! A successful call does not throw; no GPU needed.
BOOST_AUTO_TEST_CASE( test_success )
{
  BOOST_REQUIRE_NO_THROW( nest::gpu::check_cuda( cudaSuccess, "nothing" ) );
}

//! A failed call throws CUDAError with the code, the CUDA error name, the operation and the call site.
BOOST_AUTO_TEST_CASE( test_failure_message )
{
  try
  {
    nest::gpu::check_cuda( cudaErrorInvalidValue, "test operation" );
    BOOST_FAIL( "check_cuda did not throw" );
  }
  catch ( const nest::gpu::CUDAError& error )
  {
    BOOST_REQUIRE_EQUAL( error.code(), cudaErrorInvalidValue );
    const std::string message = error.what();
    BOOST_TEST( message.find( "cudaErrorInvalidValue" ) != std::string::npos );
    BOOST_TEST( message.find( "test operation" ) != std::string::npos );
    BOOST_TEST( message.find( "test_cuda_error.h:" ) != std::string::npos );
  }
}

//! CUDAError is a std::runtime_error, which PyNEST raises as RuntimeError.
BOOST_AUTO_TEST_CASE( test_runtime_error )
{
  BOOST_REQUIRE_THROW( nest::gpu::check_cuda( cudaErrorInvalidValue ), std::runtime_error );
}

namespace
{

//! A host function, which is not a valid kernel.
void
not_a_kernel()
{
}

}  // namespace

//! check_last_error reports a pending error once: the error state is cleared when it throws.
BOOST_AUTO_TEST_CASE( test_check_last_error, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  BOOST_REQUIRE_NO_THROW( nest::gpu::check_last_error( "clean state" ) );
  const cudaError_t launch =
    cudaLaunchKernel( reinterpret_cast< const void* >( &not_a_kernel ), dim3( 1 ), dim3( 1 ), nullptr, 0, nullptr );
  BOOST_REQUIRE_NE( launch, cudaSuccess );
  try
  {
    nest::gpu::check_last_error( "invalid launch" );
    BOOST_FAIL( "check_last_error did not throw" );
  }
  catch ( const nest::gpu::CUDAError& error )
  {
    BOOST_REQUIRE_EQUAL( error.code(), launch );
  }
  BOOST_REQUIRE_NO_THROW( nest::gpu::check_last_error( "after the error was reported" ) );
}

BOOST_AUTO_TEST_SUITE_END()

#endif /* TEST_CUDA_ERROR_H */
