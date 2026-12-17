/*
 *  device_buffer.h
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

#ifndef DEVICE_BUFFER_H
#define DEVICE_BUFFER_H

// C++ includes:
#include <cassert>
#include <chrono>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// CUDA includes:
#include <cuda_runtime_api.h>

// Includes from nestkernel/gpu:
#include "gpu/core/cuda_error.h"
#include "gpu/core/device_memory_tracker.h"

namespace nest
{
namespace gpu
{

/**
 * Owning array of elements in device memory.
 *
 * The buffer allocates with cudaMalloc, frees in its destructor and reports both to a
 * DeviceMemoryTracker. It can be moved but not copied, so every allocation has exactly one
 * owner and is released on every path, including exceptions. All CUDA failures throw
 * CUDAError.
 *
 * @note Not thread-safe; see DeviceMemoryTracker.
 */
template < typename T >
class DeviceBuffer
{
  static_assert( std::is_trivially_copyable_v< T >, "DeviceBuffer holds trivially copyable types only." );

public:
  /**
   * Create an empty buffer that is not attached to a tracker; it can only be moved into.
   */
  DeviceBuffer() = default;

  /**
   * Create a buffer of size elements, with uninitialized content.
   *
   * @param tracker  The tracker that accounts for this buffer; it must outlive the buffer.
   * @param size     Number of elements; 0 allocates nothing.
   * @throws CUDAError if the allocation fails.
   */
  explicit DeviceBuffer( DeviceMemoryTracker& tracker, std::size_t size = 0 );

  DeviceBuffer( const DeviceBuffer& ) = delete;
  DeviceBuffer& operator=( const DeviceBuffer& ) = delete;

  /**
   * Take over the memory of other, which becomes empty.
   */
  DeviceBuffer( DeviceBuffer&& other ) noexcept;

  /**
   * Release this buffer's memory and take over the memory of other, which becomes empty.
   */
  DeviceBuffer& operator=( DeviceBuffer&& other ) noexcept;

  /**
   * Release the memory.
   */
  ~DeviceBuffer();

  /**
   * Device pointer to the first element, or nullptr if nothing is allocated.
   */
  T*
  data() noexcept
  {
    return data_;
  }

  /**
   * Device pointer to the first element, or nullptr if nothing is allocated.
   */
  const T*
  data() const noexcept
  {
    return data_;
  }

  /**
   * Number of elements in use.
   */
  std::size_t
  size() const noexcept
  {
    return size_;
  }

  /**
   * Number of elements allocated.
   */
  std::size_t
  capacity() const noexcept
  {
    return capacity_;
  }

  /**
   * True if no elements are in use.
   */
  bool
  empty() const noexcept
  {
    return size_ == 0;
  }

  /**
   * Set the number of elements in use, discarding the content.
   *
   * Memory is reallocated only if size exceeds the capacity; the new capacity is then
   * size + margin, so that repeated growth does not reallocate every time. The content is
   * not preserved in either case. This replaces NEST GPU's CUDAREALLOCIFSMALLER.
   *
   * @param size    New number of elements.
   * @param margin  Extra elements to allocate when reallocating.
   * @throws std::length_error if size + margin elements exceed the address space; the
   *         buffer is then unchanged.
   * @throws CUDAError if the allocation fails; the buffer is then empty.
   */
  void resize_discard( std::size_t size, std::size_t margin = 0 );

  /**
   * Free the memory; the buffer becomes empty and stays attached to its tracker.
   */
  void release() noexcept;

  /**
   * Set all bytes of the elements in use to zero.
   *
   * @throws CUDAError if the operation fails.
   */
  void fill_zero();

  /**
   * Copy n elements from host memory to the elements [offset, offset + n).
   *
   * @throws CUDAError if the copy fails.
   */
  void copy_from_host( const T* source, std::size_t n, std::size_t offset = 0 );

  /**
   * Copy the elements [offset, offset + n) to host memory.
   *
   * @throws CUDAError if the copy fails.
   */
  void copy_to_host( T* destination, std::size_t n, std::size_t offset = 0 ) const;

private:
  //! Allocate capacity elements into an empty buffer.
  void allocate_( std::size_t capacity );

  DeviceMemoryTracker* tracker_ = nullptr;  //!< Accounts for the allocation; not owned.
  T* data_ = nullptr;                       //!< Device memory, owned.
  std::size_t size_ = 0;                    //!< Elements in use.
  std::size_t capacity_ = 0;                //!< Elements allocated.
};


template < typename T >
DeviceBuffer< T >::DeviceBuffer( DeviceMemoryTracker& tracker, const std::size_t size )
  : tracker_( &tracker )
{
  resize_discard( size );
}


template < typename T >
DeviceBuffer< T >::DeviceBuffer( DeviceBuffer&& other ) noexcept : tracker_( other.tracker_ ),
                                                                   data_( std::exchange( other.data_, nullptr ) ),
                                                                   size_( std::exchange( other.size_, 0 ) ),
                                                                   capacity_( std::exchange( other.capacity_, 0 ) )
{
}


template < typename T >
DeviceBuffer< T >&
DeviceBuffer< T >::operator=( DeviceBuffer&& other ) noexcept
{
  if ( this != &other )
  {
    release();
    tracker_ = other.tracker_;
    data_ = std::exchange( other.data_, nullptr );
    size_ = std::exchange( other.size_, 0 );
    capacity_ = std::exchange( other.capacity_, 0 );
  }
  return *this;
}


template < typename T >
DeviceBuffer< T >::~DeviceBuffer()
{
  release();
}


template < typename T >
void
DeviceBuffer< T >::resize_discard( const std::size_t size, const std::size_t margin )
{
  if ( size > capacity_ )
  {
    // The byte count must not wrap around, or cudaMalloc would allocate less than capacity_.
    constexpr std::size_t max_elements = std::numeric_limits< std::size_t >::max() / sizeof( T );
    if ( size > max_elements or margin > max_elements - size )
    {
      throw std::length_error( "DeviceBuffer: " + std::to_string( size ) + " + " + std::to_string( margin )
        + " elements exceed the address space" );
    }
    release();
    allocate_( size + margin );
  }
  size_ = size;
}


template < typename T >
void
DeviceBuffer< T >::release() noexcept
{
  if ( data_ != nullptr )
  {
    const auto start = std::chrono::steady_clock::now();
    // Destructors must not throw, and at program exit the runtime may already be unloading:
    // the result of cudaFree is ignored and the error state cleared.
    cudaFree( data_ );
    cudaGetLastError();
    const std::chrono::duration< double > elapsed = std::chrono::steady_clock::now() - start;
    tracker_->record_release( capacity_ * sizeof( T ), elapsed.count() );
  }
  data_ = nullptr;
  size_ = 0;
  capacity_ = 0;
}


template < typename T >
void
DeviceBuffer< T >::fill_zero()
{
  if ( size_ > 0 )
  {
    check_cuda( cudaMemset( data_, 0, size_ * sizeof( T ) ), "cudaMemset of a device buffer" );
  }
}


template < typename T >
void
DeviceBuffer< T >::copy_from_host( const T* const source, const std::size_t n, const std::size_t offset )
{
  assert( offset + n <= size_ );
  if ( n > 0 )
  {
    check_cuda(
      cudaMemcpy( data_ + offset, source, n * sizeof( T ), cudaMemcpyHostToDevice ), "copy from host to device" );
  }
}


template < typename T >
void
DeviceBuffer< T >::copy_to_host( T* const destination, const std::size_t n, const std::size_t offset ) const
{
  assert( offset + n <= size_ );
  if ( n > 0 )
  {
    check_cuda(
      cudaMemcpy( destination, data_ + offset, n * sizeof( T ), cudaMemcpyDeviceToHost ), "copy from device to host" );
  }
}


template < typename T >
void
DeviceBuffer< T >::allocate_( const std::size_t capacity )
{
  assert( data_ == nullptr );
  if ( capacity == 0 )
  {
    return;
  }
  assert( tracker_ != nullptr );
  const std::size_t bytes = capacity * sizeof( T );
  const auto start = std::chrono::steady_clock::now();
  void* memory = nullptr;
  check_cuda( cudaMalloc( &memory, bytes ), "cudaMalloc of " + std::to_string( bytes ) + " bytes" );
  const std::chrono::duration< double > elapsed = std::chrono::steady_clock::now() - start;
  tracker_->record_allocation( bytes, elapsed.count() );
  data_ = static_cast< T* >( memory );
  capacity_ = capacity;
}

}  // namespace gpu
}  // namespace nest

#endif /* #ifndef DEVICE_BUFFER_H */
