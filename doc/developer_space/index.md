# Developer Guides {#devdoc_index}

This section contains internal documentation for NEST developers. It covers
architecture decisions, design rationale, coding conventions, and other
material relevant to contributors working on the **NEST source code**. The entire
C++ codebase is rendered with Doxygen (see below).

Please ensure you are familiar with [all the relevant workflows for contributing
code and documentation](https://nest-simulator.readthedocs.io/en/latest/contribute/index.html#contribute-to-nest).

If you have ideas on improving these docs or if you find errors, please create an issue on GitHub!

## Contents

- \subpage devdoc_architecture "Architecture Overview" — High-level structure of
  the NEST simulator: subsystems, their responsibilities, and how they interact.

- \subpage devdoc_design_decisions "Design Decisions" — A log of significant
  architectural and API choices, with the context and reasoning behind them.

- \subpage devdoc_coding_conventions "Coding Conventions" — C++ style rules,
  naming schemes, and patterns used throughout the codebase.

- \subpage devdoc_workflow "Developer Documentation Workflow" — How to write
  Doxygen comments, build docs locally, and review the CI artifact on pull requests.

- \subpage devdoc_gpu_backend_history "GPU backend: NEST GPU history" — How the
  development history of NEST GPU is recorded in NEST, and how to browse it.
- \subpage devdoc_gpu_backend_build "GPU backend: build" — The `with-gpu` options, the layout
  of `nestkernel/gpu/` and the rules for GPU code.
- \subpage devdoc_gpu_backend_validation "GPU backend: validation" — How the GPU backend is
  validated against the CPU backend: spiking statistics and connectivity (Single Angle Similarity).

### C++ code documentation

- \ref nest "nest namespace"
- [Class list](annotated.html)
- [All namespaces](namespaces.html)
- [File list](files.html)
