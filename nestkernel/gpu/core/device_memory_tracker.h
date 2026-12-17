/*
 *  device_memory_tracker.h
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

#ifndef DEVICE_MEMORY_TRACKER_H
#define DEVICE_MEMORY_TRACKER_H

// C++ includes:
#include <cstddef>

namespace nest
{
namespace gpu
{

/**
 * Account for the device memory of one GPU backend instance.
 *
 * Every DeviceBuffer reports its allocations and releases to a tracker, which keeps the
 * bytes in use, their peak, the number of live allocations and the time spent in
 * allocation and release calls. The tracker is owned by the backend, so a kernel reset
 * starts from zero; it must outlive all buffers that report to it.
 *
 * @note Not thread-safe: device memory is allocated and released by one host thread.
 */
class DeviceMemoryTracker
{
public:
  /**
   * Record an allocation.
   *
   * @param bytes    Size of the allocation.
   * @param seconds  Time spent in the allocation call.
   */
  void record_allocation( std::size_t bytes, double seconds );

  /**
   * Record the release of an allocation recorded before.
   *
   * @param bytes    Size of the allocation.
   * @param seconds  Time spent in the release call.
   */
  void record_release( std::size_t bytes, double seconds );

  /**
   * Set the peak to the bytes currently in use, for example after network construction.
   */
  void reset_peak();

  /**
   * Bytes currently allocated.
   */
  std::size_t
  get_used_bytes() const
  {
    return used_bytes_;
  }

  /**
   * Largest number of bytes allocated at once since construction or reset_peak().
   */
  std::size_t
  get_peak_bytes() const
  {
    return peak_bytes_;
  }

  /**
   * Number of live allocations.
   */
  std::size_t
  get_num_allocations() const
  {
    return num_allocations_;
  }

  /**
   * Total time in seconds spent in allocation calls.
   */
  double
  get_allocation_time() const
  {
    return allocation_time_;
  }

  /**
   * Total time in seconds spent in release calls.
   */
  double
  get_release_time() const
  {
    return release_time_;
  }

private:
  std::size_t used_bytes_ = 0;       //!< Bytes currently allocated.
  std::size_t peak_bytes_ = 0;       //!< Peak of used_bytes_.
  std::size_t num_allocations_ = 0;  //!< Live allocations.
  double allocation_time_ = 0.0;     //!< Seconds spent in allocation calls.
  double release_time_ = 0.0;        //!< Seconds spent in release calls.
};

}  // namespace gpu
}  // namespace nest

#endif /* #ifndef DEVICE_MEMORY_TRACKER_H */
