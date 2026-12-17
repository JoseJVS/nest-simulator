/*
 *  test_device_memory.h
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

#ifndef TEST_DEVICE_MEMORY_H
#define TEST_DEVICE_MEMORY_H

// C++ includes:
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

// Includes from nestkernel/gpu:
#include "gpu/core/device_buffer.h"
#include "gpu/core/device_memory_tracker.h"

// Includes from cpptests/gpu:
#include "gpu_preconditions.h"

BOOST_AUTO_TEST_SUITE( test_device_memory )

//! The tracker accounts for bytes in use, their peak and live allocations; no GPU needed.
BOOST_AUTO_TEST_CASE( test_tracker )
{
  nest::gpu::DeviceMemoryTracker tracker;
  tracker.record_allocation( 100, 0.5 );
  tracker.record_allocation( 50, 0.25 );
  tracker.record_release( 100, 0.125 );
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 50 );
  BOOST_REQUIRE_EQUAL( tracker.get_peak_bytes(), 150 );
  BOOST_REQUIRE_EQUAL( tracker.get_num_allocations(), 1 );
  BOOST_REQUIRE_EQUAL( tracker.get_allocation_time(), 0.75 );
  BOOST_REQUIRE_EQUAL( tracker.get_release_time(), 0.125 );
  tracker.reset_peak();
  BOOST_REQUIRE_EQUAL( tracker.get_peak_bytes(), 50 );
}

//! Empty buffers allocate nothing; no GPU needed.
BOOST_AUTO_TEST_CASE( test_empty_buffer )
{
  nest::gpu::DeviceMemoryTracker tracker;
  nest::gpu::DeviceBuffer< double > buffer( tracker );
  BOOST_REQUIRE( buffer.empty() );
  BOOST_REQUIRE( buffer.data() == nullptr );
  BOOST_REQUIRE_EQUAL( tracker.get_num_allocations(), 0 );
}

//! A size whose byte count would overflow throws before any CUDA call and leaves the buffer unchanged; no GPU needed.
BOOST_AUTO_TEST_CASE( test_size_overflow )
{
  nest::gpu::DeviceMemoryTracker tracker;
  nest::gpu::DeviceBuffer< double > buffer( tracker );
  const std::size_t max = std::numeric_limits< std::size_t >::max();
  BOOST_REQUIRE_THROW( buffer.resize_discard( max / 2 ), std::length_error );
  BOOST_REQUIRE_THROW( buffer.resize_discard( 1, max ), std::length_error );
  BOOST_REQUIRE( buffer.empty() );
  BOOST_REQUIRE_EQUAL( tracker.get_num_allocations(), 0 );
}

//! Data copied to the device and back is unchanged; the buffer frees its memory when destroyed.
BOOST_AUTO_TEST_CASE( test_round_trip, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  nest::gpu::DeviceMemoryTracker tracker;
  {
    std::vector< int > host( 1000 );
    std::iota( host.begin(), host.end(), 0 );
    nest::gpu::DeviceBuffer< int > buffer( tracker, host.size() );
    BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), host.size() * sizeof( int ) );
    buffer.copy_from_host( host.data(), host.size() );
    std::vector< int > back( host.size(), -1 );
    buffer.copy_to_host( back.data(), back.size() );
    BOOST_REQUIRE( back == host );

    buffer.fill_zero();
    buffer.copy_to_host( back.data(), 10, 990 );
    BOOST_REQUIRE_EQUAL( back[ 0 ], 0 );
    BOOST_REQUIRE_EQUAL( back[ 9 ], 0 );
  }
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 0 );
  BOOST_REQUIRE_EQUAL( tracker.get_num_allocations(), 0 );
  BOOST_REQUIRE_EQUAL( tracker.get_peak_bytes(), 1000 * sizeof( int ) );
}

//! resize_discard reallocates only when the size exceeds the capacity, then with the margin.
BOOST_AUTO_TEST_CASE( test_resize_discard, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  nest::gpu::DeviceMemoryTracker tracker;
  nest::gpu::DeviceBuffer< float > buffer( tracker, 10 );
  const float* first = buffer.data();

  buffer.resize_discard( 5 );
  BOOST_REQUIRE_EQUAL( buffer.size(), 5 );
  BOOST_REQUIRE_EQUAL( buffer.capacity(), 10 );
  BOOST_REQUIRE( buffer.data() == first );

  buffer.resize_discard( 20, 4 );
  BOOST_REQUIRE_EQUAL( buffer.size(), 20 );
  BOOST_REQUIRE_EQUAL( buffer.capacity(), 24 );
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 24 * sizeof( float ) );
  BOOST_REQUIRE_EQUAL( tracker.get_num_allocations(), 1 );
  BOOST_REQUIRE_EQUAL( tracker.get_peak_bytes(), 24 * sizeof( float ) );

  buffer.release();
  BOOST_REQUIRE( buffer.empty() );
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 0 );
}

//! Moving a buffer transfers ownership: the source is empty, the memory is freed once.
BOOST_AUTO_TEST_CASE( test_move, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  nest::gpu::DeviceMemoryTracker tracker;
  nest::gpu::DeviceBuffer< char > source( tracker, 64 );
  const char* memory = source.data();

  nest::gpu::DeviceBuffer< char > target( std::move( source ) );
  BOOST_REQUIRE( source.data() == nullptr );
  BOOST_REQUIRE( target.data() == memory );

  nest::gpu::DeviceBuffer< char > other( tracker, 32 );
  other = std::move( target );
  BOOST_REQUIRE( other.data() == memory );
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 64 );
  BOOST_REQUIRE_EQUAL( tracker.get_num_allocations(), 1 );
}

//! A failed allocation throws CUDAError and leaves the buffer empty and the tracker unchanged.
BOOST_AUTO_TEST_CASE( test_allocation_failure, *boost::unit_test::precondition( nest::gpu_test::gpu_available ) )
{
  nest::gpu::DeviceMemoryTracker tracker;
  nest::gpu::DeviceBuffer< char > buffer( tracker, 16 );
  // More bytes than any device has.
  BOOST_REQUIRE_THROW( buffer.resize_discard( std::size_t( 1 ) << 50 ), nest::gpu::CUDAError );
  BOOST_REQUIRE( buffer.empty() );
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 0 );
  // The device is still usable.
  buffer.resize_discard( 16 );
  BOOST_REQUIRE_EQUAL( tracker.get_used_bytes(), 16 );
}

BOOST_AUTO_TEST_SUITE_END()

#endif /* TEST_DEVICE_MEMORY_H */
