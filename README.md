# MEC-DGAPO core algorithm

MEC-DGAPO is a MATLAB integer, bi-objective optimizer with APO candidate
generation, decomposition guidance, Pareto acceptance, and a bounded archive.
This package contains the final algorithm and its three required shared helpers.
It does not contain the MEC system model, experiment runners, inputs, or results,
and is not a complete reproduction package for the paper's experiments.

## Files and dependencies

- `MEC_DGAPO.m`: optimizer, including its local initialization, candidate,
  decomposition, acceptance, and budget-control functions.
- `update_archive.m`: nondominated archive update, objective-row deduplication,
  and crowding-based truncation; called directly by the optimizer.
- `dominates.m`: minimization Pareto-dominance test; called directly by the
  optimizer and by the archive helper.
- `calculate_crowding_distance.m`: crowding distance; called directly by the
  optimizer and by the archive helper.

The research environment used MATLAB R2024b. Static inspection identified no
additional toolbox dependency in these four files. User callbacks may have their
own dependencies. This minimal package has not been execution-tested as part of
its preparation; compatibility with other MATLAB releases has not been tested.
Keep all four `.m` files on the MATLAB search path.

## Interface

```matlab
[archive, archive_vals, run_stats] = MEC_DGAPO( ...
    fitness_fcn, nvars_size, lb, ub, pop_size, max_iter, repair_fcn, options);
```

- `nvars_size`: two-element decision-matrix size `[number_of_rows, number_of_columns]`.
- `lb`, `ub`: finite, compatible lower/upper bounds (scalars or same-sized
  matrices), defining a nonempty integer search space.
- `fitness_fcn`: caller-supplied handle `f = fitness_fcn(X)` returning a finite
  numeric **1-by-2 row vector**. Both objectives are minimized. Convert a
  maximization objective outside the optimizer (for example, return negative
  profit). Supply all model data through your callback or its closure.
- `repair_fcn`: handle `X_repaired = repair_fcn(X)` returning a feasible integer
  matrix with the same shape and compatible bounds. Pass `[]` only when external
  repair is unnecessary. Model-specific capacity, coverage, routing, and other
  constraints are the caller's responsibility.
- `pop_size`: integer population size compatible with the configured neighbor
  operators; `max_iter`: iteration limit when `options.max_nfe` is infinite.
- `options`: optional structure; omitted/empty fields use defaults defined in
  `apply_default_options_v2` inside `MEC_DGAPO.m`. With a finite integer
  `max_nfe >= pop_size`, actual objective evaluations control termination instead
  of `max_iter`. Unchanged-candidate skipping is enabled by default; the global
  repair cache is disabled by default. Callbacks should be deterministic for a
  fixed decision matrix. A zero-evaluation stall guard can raise an error.

For MEC-style matrix bounds (first row bounded by 0 and 1), the implementation
interprets the first row as site activation and subsequent rows as service
replica counts, with columns representing sites. Its structured initialization
and guidance retain positional service priorities. Use an encoding consistent
with these mechanisms; this is not an encoding-independent optimizer.
Defaults include automatic guidance decisions based on the bounds and size.
They are not a substitute for the paper's separately specified run configuration.

## Calling from your application

After defining your callbacks, dimensions, bounds, and run controls:

```matlab
addpath('path/to/MEC-DGAPO_Public_Minimal');
[archive, archive_vals, run_stats] = MEC_DGAPO( ...
    @my_objectives, nvars_size, lb, ub, pop_size, max_iter, ...
    @my_repair, options);
```

`my_objectives` and `my_repair` are supplied by the caller; they are not bundled.
The snippet documents the interface and is not a standalone experiment.
The algorithm uses MATLAB's random stream; the caller controls its state.

`archive` is a cell array of retained decision matrices. Row `k` of
`archive_vals` contains the two minimized objective values for `archive{k}`.
This bounded, nondominated archive is not a certified global Pareto front.
`run_stats` reports actual NFE, skips, completed iterations, and mechanism
counters; its complete fields are defined in the source. No separate reporting
archive or paper-level postprocessing is included.


## Research-use permission

The rights holders permit researchers, without charge, to download, run, and modify this code for non-commercial research, including verification and reproduction of the associated study and methodological comparisons. This permission does not grant commercial-use rights or permission to redistribute modified versions. Existing third-party copyright notices and applicable licence terms remain in force. No OSI-approved open-source licence is offered, and no LICENSE file is added.
