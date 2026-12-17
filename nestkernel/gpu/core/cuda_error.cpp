/*
 *  cuda_error.cpp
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

#include "gpu/core/cuda_error.h"

// C++ includes:
#include <string>

namespace nest
{
namespace gpu
{

namespace
{

std::string
compose_message( const cudaError_t code, const std::string_view operation, const std::source_location& location )
{
  std::string message =
    std::string( "CUDA error " ) + cudaGetErrorName( code ) + " (" + cudaGetErrorString( code ) + ")";
  if ( not operation.empty() )
  {
    message += " in ";
    message += operation;
  }
  message += " at " + std::string( location.file_name() ) + ":" + std::to_string( location.line() );
  return message;
}

}  // namespace


CUDAError::CUDAError( const cudaError_t code, const std::string_view operation, const std::source_location& location )
  : std::runtime_error( compose_message( code, operation, location ) )
  , code_( code )
{
}


void
throw_cuda_error( const cudaError_t code, const std::string_view operation, const std::source_location& location )
{
  // Reset the last-error state, so that a non-sticky error is not reported again by a later
  // check. After a sticky error (e.g. an illegal memory access) the device stays unusable.
  cudaGetLastError();
  throw CUDAError( code, operation, location );
}

}  // namespace gpu
}  // namespace nest
