# Profiling

A profiler that intercepts MPI calls shows how long `MPI_Alltoallv` takes, but not which KaMPIng-v2 operation issued
it, or how much time went into exchanging counts and resizing buffers. KaMPIng-v2 can report these steps as named,
nested *regions* to the profiling tool of your choice, without changes to your communication code.

This is off by default, and then compiles to nothing.

## Setup

1. Configure with `-DKAMPING_V2_ENABLE_INSTRUMENTATION=ON`. This applies to all targets that link `kamping::v2`. If you
   use an installed KaMPIng-v2, set it when installing.
2. Install the functions of your tool, before you communicate. For [Caliper](https://github.com/LLNL/Caliper):

```cpp
#include <caliper/cali.h>
#include <kamping/v2.hpp>

kamping::v2::instrumentation::active_hooks = {
    cali_begin_region, cali_end_region
};
```

KaMPIng-v2 does not depend on Caliper. A hook is any function that takes the name of the region, so other tools need
at most a small lambda:

```cpp
kamping::v2::instrumentation::active_hooks = {
    [](char const* name) { my_tool_push(name); },
    [](char const*) { my_tool_pop(); }
};
```

Assign `{}` to stop reporting. Without the option, `active_hooks` does not exist, so forgetting to enable it is a
compile error instead of an empty report.

## Reading a report

Running with `CALI_CONFIG="runtime-report(profile.mpi)"` prints a report like this one, for an `alltoallv` into
`buf | views::auto_counts() | views::auto_displs() | views::resize_v` (times shortened to the average per rank):

```text
Path                          Avg time/rank
kamping.alltoallv                  0.004563
  kamping.infer                    0.000921
    kamping.count_exchange         0.000714
      MPI_Alltoall                 0.000538
  kamping.displs                   0.000222
  kamping.resize                   0.000322
  MPI_Alltoallv                    0.002640
```

| Region | What happens in it |
|--------|--------------------|
| `kamping.<operation>` | The whole call, e.g. `kamping.alltoallv` |
| `kamping.infer` | Obtaining receive sizes before the operation, see {doc}`receive-buffers` |
| `kamping.probe` | Waiting for a message to learn its size (`recv`, `irecv`) |
| `kamping.count_exchange` | Exchanging the counts of `alltoallv` and `allgatherv` |
| `kamping.flatten` | Copying a nested send buffer into a flat one (`views::flatten_v`) |
| `kamping.displs` | Computing displacements (`views::auto_displs`) |
| `kamping.resize` | Resizing the receive buffer (`views::resize`, `views::resize_v`) |

A few things to know when interpreting the numbers:

- Only steps that run are reported. With known counts and displacements, only the operation and an almost empty
  `kamping.infer` remain.
- The region of a non-blocking operation, e.g. `kamping.isend`, covers the call that starts it. Time spent in `wait()`
  appears as the MPI call only.
- Views do their work when they are first read. If the counts are exchanged, that is during the exchange, so
  `kamping.flatten` is then nested in `kamping.count_exchange`.
- Barriers and probes that you call yourself have no region: they are a single MPI call, which the tool already sees.

## Regions of dstl

`dstl::grid_alltoallv` reports its steps in the same way. On a two-dimensional grid with `layout::ordered_by_source`:

```text
dstl.grid_alltoallv
  dstl.pack                 copying the send data into routing order
  dstl.phase_0              routing along dimension 0, the most remote one
    kamping.alltoall        exchanging the counts
    kamping.alltoallv       exchanging the data
    dstl.source_labels      exchanging the source of each element
    dstl.rebin              regrouping the data for the next phase
  dstl.phase_1              routing along dimension 1
    kamping.alltoall
    kamping.alltoallv
    dstl.source_labels
    dstl.reorder_by_source  sorting the elements by source
```

The number of a phase is its dimension, so `dstl.phase_0` communicates on `grid.subcomm(0)`; dimensions from 8 on share
`dstl.phase_8+`. With `layout::unordered`, `dstl.source_labels` and `dstl.reorder_by_source` do not occur, so comparing
the two shows what ordering costs. The other dstl algorithms have no regions of their own yet.

## Reference

```{doxygentypedef} kamping::v2::instrumentation::hook
```

```{doxygenstruct} kamping::v2::instrumentation::hooks
:members:
```

```{doxygenvariable} kamping::v2::instrumentation::active_hooks
```
