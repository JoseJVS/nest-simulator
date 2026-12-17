# testsuite/cpptests/gpu/CMakeLists.txt
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.

# C++ unit tests of the GPU backend core. They link only nestgpucore, not the NEST kernel.
add_executable( run_all_gpu_cpptests run_all_gpu.cpp )

target_link_libraries( run_all_gpu_cpptests PRIVATE nestgpucore Boost::headers )

install( TARGETS run_all_gpu_cpptests RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} )
add_test( NAME gpu_cpptests COMMAND ${CMAKE_INSTALL_FULL_BINDIR}/run_all_gpu_cpptests )
