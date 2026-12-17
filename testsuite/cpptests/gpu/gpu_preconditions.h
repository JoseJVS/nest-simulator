/*
 *  gpu_preconditions.h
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

#ifndef GPU_PRECONDITIONS_H
#define GPU_PRECONDITIONS_H

#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

// Includes from nestkernel/gpu:
#include "gpu/core/device_info.h"

namespace nest
{
namespace gpu_test
{

/**
 * Precondition for test cases that need a GPU: they are skipped without one.
 */
inline boost::test_tools::assertion_result
gpu_available( boost::unit_test::test_unit_id )
{
  return nest::gpu::device_count() > 0;
}

}  // namespace gpu_test
}  // namespace nest

#endif /* GPU_PRECONDITIONS_H */
