# GPU backend: build {#devdoc_gpu_backend_build}

The GPU backend is optional. NEST builds without it by default and then needs
no CUDA toolkit. This page describes how the backend is built and the rules
its code follows; the user-facing options are documented in the CMake options
of the installation guide.

## Options

| Option | Meaning |
|---|---|
| `-Dwith-gpu=ON` | Build the GPU backend. Needs the CUDA toolkit 12.0 or newer (the first `nvcc` that compiles C++20) and CMake 3.24 or newer. No GPU is needed to build. |
| `-Dwith-gpu-arch=<archs>` | CUDA architectures, default `80`: a list such as `80;90`, with optional `-real`/`-virtual` suffixes, or `native`, `all`, `all-major`. `CMAKE_CUDA_ARCHITECTURES` or the `CUDAARCHS` environment variable take precedence. |
| `-DCUDAToolkit_ROOT=<dir>` | Use the toolkit in `<dir>`; its `nvcc` becomes the CUDA compiler unless `CMAKE_CUDA_COMPILER` or `CUDACXX` is given. Accepted, and ignored, when the backend is off. |

`nvcc` compiles host code with the C++ compiler that builds the rest of NEST
(`CMAKE_CUDA_HOST_COMPILER`, unless given). GPU code is compiled as C++20. NEST's
`with-optimize`, `with-warning` and `with-debug` flags are passed to the host
compiler of `nvcc` as well; with `with-debug`, device code also gets debug
information (`nvcc -G`), which turns off device-code optimization.

A GPU build defines `HAVE_GPU` in `config.h`, and `nest.build_info` contains
`have_gpu` and `gpu_runtime_version` (for example 12040 for CUDA 12.4).

## Layout

| Path | Content |
|---|---|
| `nestkernel/gpu/CMakeLists.txt` | The static library `nestgpucore`, linked privately into `nestkernel` |
| `nestkernel/gpu/core/` | CUDA code of the backend. It includes no NEST kernel headers and never calls `kernel()`, so it can be tested without the kernel. |
| `testsuite/cpptests/gpu/` | The Boost.Test executable `run_all_gpu_cpptests`, linked only against `nestgpucore` |

`nestgpucore` uses separable compilation, so kernels may call device functions
of other translation units. Because `nestkernel` and the Python module are linked
as C++, the library resolves its device symbols itself
(`CUDA_RESOLVE_DEVICE_SYMBOLS`). It links the static CUDA runtime, so the Python
module needs no `libcudart` at run time; only the driver is needed, and only
when a GPU is used.

**Intel CET.** With compilers that enable `-fcf-protection` by default (for
example Ubuntu's GCC), NEST's objects carry the GNU property that marks them as
compatible with Intel CET (indirect branch tracking and shadow stacks), and
the linker marks a module only if all its inputs carry it. The object in
`libcudart_static.a` does not, so a GPU build's Python module is not marked as
CET-compatible, and its PLT stubs use the classic layout; builds without the
GPU backend are unchanged. Compiled CPU code is identical either way. The
effect: a GPU-enabled NEST cannot run in a process that enforces CET shadow
stacks, which is opt-in on Linux. Linking the shared runtime would not avoid
this (loading `libcudart.so` affects the process in the same way), and forcing
the marking with linker flags would claim a protection the runtime lacks.

## Rules for GPU code

- **CUDA stays inside `nestkernel/gpu/`.** Headers in `nestkernel/gpu/` use
  `.cuh` if they need `nvcc` (device code) and are then included only from
  `.cu` files; `.h` headers may use the CUDA runtime's host API, which any C++
  compiler handles. Only sources in `nestkernel/gpu/` include them: no CUDA
  header reaches `nest.h`, the Cython declarations or the installed headers.
- **File names.** Files are included through their subdirectory
  (`gpu/core/device_info.h`), or carry a `gpu_` prefix, so that no header name
  collides with a header in `nestkernel/`.
- **Kernel launches.** NEST's clang-format style puts spaces inside angle
  brackets and breaks the triple-chevron launch syntax. Kernels are launched
  with `nest::gpu::launch_kernel()` (`gpu/core/kernel_launch.cuh`), which
  converts the arguments to the kernel's parameter types like a chevron launch.
- **Quality checks.** clang-format, the copyright-header check, the
  forbidden-types check and the Python-in-kernel check cover `.cu` and `.cuh`
  files. cppcheck checks `.h` and `.cpp` files in its directory scan; `.cu`
  and `.cuh` files are passed to it explicitly in a second run, with
  `__global__`, `__device__` and `__host__` defined away.
- **Integer types.** As in the CPU kernel, indices, sizes, MPI ranks and
  thread IDs are `size_t` (the same type as `std::size_t`). CUDA's own APIs keep
  their types, for example `int` device IDs.
- **Errors.** Every CUDA call whose failure is an error is checked with
  `check_cuda()` (`gpu/core/cuda_error.h`), which throws `CUDAError` naming the
  CUDA error, the operation and the call site (`std::source_location`, no
  macros). `check_last_error()` checks the pending error
  (`cudaPeekAtLastError`) after calls that launch kernels without returning a
  status. Kernels run asynchronously: their errors appear at the next
  synchronizing call, such as `synchronize_device()`. To debug, run with
  `CUDA_LAUNCH_BLOCKING=1`, which makes every launch synchronous. The GPU core
  includes no NEST kernel headers, so `CUDAError` derives from
  `std::runtime_error`; the GPU managers translate it into a `KernelException`.
- **Device memory.** Device memory is owned by `DeviceBuffer<T>`
  (`gpu/core/device_buffer.h`): move-only, freed in its destructor, and
  accounted in a `DeviceMemoryTracker` (bytes in use, peak, live allocations,
  time in allocation calls) that the backend owns. No raw `cudaMalloc`/`cudaFree`.
  The tracker counts only buffer allocations; free and total device memory,
  which also include the CUDA context and library workspaces, come from
  `cudaMemGetInfo`. These replace NEST GPU's `cuda_error.h`; its `CURAND_CALL`
  check gets a `check_cuda` counterpart when cuRAND is first used.
- **Device selection.** Each process selects device `local_rank % device_count`
  (`select_device()`), where `local_rank` is its rank among the processes on
  its node, so that a node with as many processes as GPUs gives each process its
  own GPU whatever the launcher's rank placement.
- **No global device state.** State that lives on the device is owned by
  objects, never by file-scope `__device__` or `__constant__` variables, so
  that `ResetKernel` can release and rebuild it.

## Testing

```sh
cmake -S <nest-src> -B <build> -Dwith-gpu=ON -Dwith-gpu-arch=native
cmake --build <build> && cmake --install <build>
run_all_gpu_cpptests                     # tests that need a GPU are skipped without one
python -c "import nest; print(nest.build_info['have_gpu'])"
```

Continuous integration has no GPU runners. The job `build_linux_gpu` builds
NEST with the oldest supported toolkit (CUDA 12.0) and checks the build without
a GPU. Tests that need a GPU, validation (see
\ref devdoc_gpu_backend_validation) and benchmarks run on machines with GPUs.
The full CPU test suite is also run on a GPU-enabled build, to show that the
CPU backend is unaffected.
