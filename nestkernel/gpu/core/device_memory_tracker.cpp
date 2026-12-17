/*
 *  device_memory_tracker.cpp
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

#include "gpu/core/device_memory_tracker.h"

// C++ includes:
#include <algorithm>
#include <cassert>

namespace nest
{
namespace gpu
{

void
DeviceMemoryTracker::record_allocation( const std::size_t bytes, const double seconds )
{
  used_bytes_ += bytes;
  peak_bytes_ = std::max( peak_bytes_, used_bytes_ );
  ++num_allocations_;
  allocation_time_ += seconds;
}


void
DeviceMemoryTracker::record_release( const std::size_t bytes, const double seconds )
{
  assert( bytes <= used_bytes_ and num_allocations_ > 0 );
  used_bytes_ -= bytes;
  --num_allocations_;
  release_time_ += seconds;
}


void
DeviceMemoryTracker::reset_peak()
{
  peak_bytes_ = used_bytes_;
}

}  // namespace gpu
}  // namespace nest
