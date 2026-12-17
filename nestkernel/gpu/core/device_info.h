/*
 *  device_info.h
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

#ifndef DEVICE_INFO_H
#define DEVICE_INFO_H

// C++ includes:
#include <cstddef>

namespace nest
{
namespace gpu
{

/**
 * Version of the CUDA runtime library that NEST is linked with.
 *
 * Needs neither a GPU nor a driver.
 *
 * @returns  The version as 1000 * major + 10 * minor, for example 12040 for CUDA 12.4.
 */
int runtime_version();

/**
 * Number of CUDA devices visible to this process.
 *
 * @returns  The device count, or 0 if no device or no driver is available.
 */
int device_count();

/**
 * Select the GPU of this process: device local_rank % device_count().
 *
 * local_rank is the rank of the process among the processes on its node, not the global
 * MPI rank: with launchers that place ranks round-robin across nodes, the global rank
 * modulo the device count can put two processes of a node on the same GPU. Each process
 * gets its own GPU as long as a node runs at most as many processes as it has GPUs; with
 * more processes, GPUs are shared.
 *
 * @param local_rank  Rank of this process on its node.
 * @returns           The ID of the selected device (CUDA device IDs are int).
 * @throws CUDAError if no device is available or the device cannot be selected.
 */
int select_device( size_t local_rank );

/**
 * Run a minimal kernel on the current device and check its result.
 *
 * This exercises device code that is compiled into NEST, including the device link, and
 * the device memory and error handling of the GPU core.
 *
 * @returns  true if the kernel produced the expected result.
 * @throws CUDAError if a CUDA call fails.
 */
bool run_smoke_kernel();

}  // namespace gpu
}  // namespace nest

#endif /* #ifndef DEVICE_INFO_H */
