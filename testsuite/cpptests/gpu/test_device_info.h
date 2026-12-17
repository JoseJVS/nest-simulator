/*
 *  test_device_info.h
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

#ifndef TEST_DEVICE_INFO_H
#define TEST_DEVICE_INFO_H

#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

// CUDA includes:
#include <cuda_runtime_api.h>

// Includes from nestkernel/gpu:
#include "gpu/core/device_info.h"

// Includes from cpptests/gpu:
#include "gpu_preconditions.h"

BOOST_AUTO_TEST_SUITE( test_device_info )

//! The runtime NEST is linked with is at least the minimum CUDA version (12.0); no GPU needed.
BOOST_AUTO_TEST_CASE( test_runtime_version )
{
  BOOST_REQUIRE_GE( nest::gpu::runtime_version(), 12000 );
}

//! The device count is never negative, with or without a GPU.
BOOST_AUTO_TEST_CASE( test_device_count )
{
  BOOST_REQUIRE_GE( nest::gpu::device_count(), 0 );
}

//! A kernel compiled into NEST runs on the device.
BOOST_AUTO_TEST_CASE( test_smoke_kernel, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  BOOST_REQUIRE( nest::gpu::run_smoke_kernel() );
}

//! Each local rank selects device local_rank % device_count, and that device becomes current.
BOOST_AUTO_TEST_CASE( test_select_device, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  const size_t count = static_cast< size_t >( nest::gpu::device_count() );
  for ( size_t local_rank = 0; local_rank < 2 * count + 1; ++local_rank )
  {
    const int device = nest::gpu::select_device( local_rank );
    BOOST_REQUIRE_EQUAL( device, static_cast< int >( local_rank % count ) );
    int current = -1;
    BOOST_REQUIRE_EQUAL( cudaGetDevice( &current ), cudaSuccess );
    BOOST_REQUIRE_EQUAL( current, device );
  }
  nest::gpu::select_device( 0 );
}

BOOST_AUTO_TEST_SUITE_END()

#endif /* TEST_DEVICE_INFO_H */
