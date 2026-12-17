# GPU backend: validation {#devdoc_gpu_backend_validation}

This page describes how the GPU backend is validated against the CPU backend.
Deterministic setups, such as single neurons and synapses driven by
`spike_generator` or `dc_generator` input, must match the CPU backend up to
floating-point precision. They are covered by the test suite. Anything that
involves random numbers is compared statistically, because each backend draws
from its own random streams and never reproduces the other's realization. Two
protocols cover this: one for spiking activity and one for connectivity.

## Spiking activity

### Background

The spiking statistics of NEST GPU have been compared with those of NEST in
Tiddia et al. (2022), [doi:10.3389/fninf.2022.883333](https://doi.org/10.3389/fninf.2022.883333);
Golosio et al. (2023), [doi:10.3390/app13179598](https://doi.org/10.3390/app13179598), on network
construction on a single GPU; and Golosio et al. (2026),
[doi:10.1088/2634-4386/ae65d2](https://doi.org/10.1088/2634-4386/ae65d2), on network construction on
multiple GPUs. These works used the cortical microcircuit of Potjans and Diesmann (2014), the
multi-area model of macaque cortex, and the HPC benchmark network. The same authors provide
[ngpu_cm_validation](https://github.com/gmtiddia/ngpu_cm_validation), which lays the groundwork
for comparing the spiking activity of NEST and NEST GPU, and which the GPU backend uses.

### Protocol

1. **Simulation sets.** Run the same model script in three sets of simulations: two sets
   with the CPU backend and one set with the GPU backend (`nest.SetBackend("gpu")`). Each
   set uses different random seeds, and all simulations of the sets have the same length.
   The two CPU sets differ only in their seeds. The differences between them show how much
   two correct simulations of the same model differ, and this sets the scale for judging
   the GPU backend.
2. **Recording.** Record the spikes of all neurons of each population, or of the same
   subset of neurons in every set. Discard an initial transient (for example 500 ms of
   presimulation) before the analysis.
3. **Statistics per population.** For each simulation and population, compute the
   distributions of
   - the time-averaged firing rate of each neuron;
   - the coefficient of variation of the interspike intervals (CV ISI) of each neuron
     with at least two spikes;
   - the Pearson correlation coefficients of the spike counts of pairs of neurons, binned
     in 2 ms bins, for a fixed sample of neurons (for example 200 per population).
4. **Distances.** Compare the distributions of a run of the first CPU set with those of a
   run of the second CPU set (CPU–CPU), and with those of a run of the GPU set (CPU–GPU).
   Use the Earth Mover's Distance (EMD) and the Kolmogorov-Smirnov (KS) distance. Repeat
   this for every run index to obtain a distribution of distances per statistic and
   population for each kind of pair.
5. **Acceptance.** For every statistic and population, the CPU–GPU distances must lie
   within the spread of the CPU–CPU distances. A systematic excess points to a difference
   in the models or the backend. The number of seeds determines how reliable this check
   is: a few seeds detect gross errors, while acceptance needs many seeds and long
   simulations, as in the works cited above (for example 10 s or more of biological time
   and 10 or more seeds per set).

The microcircuit also has its own reference analysis in
[microcircuit-PD14-model](https://github.com/INM-6/microcircuit-PD14-model) (`reference_data`).
It computes the same three statistics and the KS distances between all pairs of seeds of
an ensemble, and gives a second reference for the same criterion.

### Models

- **Cortical microcircuit:** Poisson input for validation; DC input only for performance
  measurements, because it removes a source of randomness that the comparison relies on.
- **HPC benchmark:** NEST's `pynest/examples/hpc_benchmark.py` uses STDP synapses for E→E
  connections. Validate first with static synapses, then with STDP. NEST's `scale` is the
  total network size, while NEST GPU's is the size per MPI process. The NEST script
  records 1000 neurons in total with one thread per process and 1000 per process
  otherwise, so make sure every set records the same neurons.
- **Comparing with NEST GPU:** the NEST GPU versions of these models differ from the NEST
  versions in details that matter for a three-way comparison. In the microcircuit, NEST
  GPU truncates weights and delays at three standard deviations from the mean and delays
  below 0.1 ms, while NEST only redraws weights that change sign and delays below 0.05 ms.
  In the HPC benchmark, NEST GPU computes rates from all local neurons after the
  presimulation, while NEST's script computes them from the recorded excitatory neurons
  including the presimulation. Compute all statistics from the spike files with the same
  analysis.

## Connectivity

No published work compares the connectivity generated by NEST and NEST GPU yet. The GPU
backend therefore compares connectivity matrices directly with the Single Angle Similarity
(SAS) of Albers et al. (2025), [doi:10.1103/PRXLife.3.023005](https://doi.org/10.1103/PRXLife.3.023005),
implemented in the [SAS](https://github.com/INM-6/SAS) package.

### Single Angle Similarity

SAS compares two real matrices of the same, arbitrary shape. It decomposes both with a
singular value decomposition and compares the angles between corresponding left and
right singular vectors, weighted by the mean of the corresponding singular values. Close
or equal singular values, whose vectors may be ordered or rotated arbitrarily, are
treated as degenerate subspaces. The score lies between 0 and 1, where 1 means identical
matrices. Two independent realizations of the same random connectivity do not score 1:
their score depends on the rule and its parameters. The protocol therefore compares
distributions of scores, not single values.

### Protocol

1. **Networks.** Connect a source population of N_pre neurons to a target population of
   N_post neurons, small enough for dense matrices (a few hundred neurons each). Use
   N_pre ≠ N_post, so that a transposed matrix fails the comparison. Test each
   probabilistic rule (`fixed_total_number`, `fixed_indegree`, `fixed_outdegree`,
   `pairwise_bernoulli`) with its options (`allow_autapses`, `allow_multapses`), and the
   rules for connecting a population to itself.
2. **Realizations.** Create K realizations per backend (for example K = 20), each with its
   own seed, and save the adjacency matrix A of each: A[i, j] is the number of connections
   from source j to target i, so multapses are counted. For weights or delays drawn from a
   distribution, also save the matrix of summed weights.
3. **Similarity distributions.** Compute SAS for all pairs within the CPU realizations
   (CPU–CPU), within the GPU realizations (GPU–GPU) and between them (CPU–GPU).
4. **Acceptance.** The CPU–GPU distribution must be indistinguishable from the CPU–CPU
   and GPU–GPU distributions. The effect size (Cohen's d, with the pooled standard
   deviation, `sas.effect_size`) of CPU–GPU against CPU–CPU should be small (to be fixed later).
5. **Checks that SAS does not cover.**
   - In- and out-degree distributions pooled over the realizations: KS distance between
     the backends.
   - Exact constraints of the rule: the total number of connections for
     `fixed_total_number`, the in-degree for `fixed_indegree`, the out-degree for
     `fixed_outdegree`, no autapses or multapses when they are disallowed.
   - Weight and delay distributions: KS distance against the CPU backend and against the
     requested distribution, including truncation bounds and rounding of delays to the
     resolution.
   - Deterministic rules (`one_to_one`, `all_to_all`) must produce identical matrices.
6. **Several MPI processes.** Assemble the full matrix from the connections of all ranks
   and repeat the comparison for each number of processes in use. Every rank must agree
   on connections that are drawn with the synchronized random stream.
