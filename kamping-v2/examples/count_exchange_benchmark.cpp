// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

// Compares count exchange strategies for alltoallv with deferred receive counts: the default MPI_Alltoall of the
// counts (count_exchange::collective) and the one-sided exchange (count_exchange::one_sided) with fence and lock_all
// synchronization.
//
// Each rank sends one element to each of its `degree` successors (rank + 1, ..., rank + degree, modulo p), so all but
// `degree` of its p counts are zero. For each strategy, the benchmark reports the time of the count exchange alone and
// of a whole alltoallv using it, as the maximum over ranks of the mean over `iterations` runs.
//
// Usage: mpirun -n <p> benchmark_v2_count_exchange [degree = 8] [iterations = 100]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>

#include <kamping/v2.hpp>

namespace v2    = kamping::v2;
namespace views = kamping::v2::views;
namespace cx    = kamping::v2::count_exchange;

namespace {
using duration = v2::clock::duration;

struct timings {
    duration count_exchange{};
    duration alltoallv{};
};

/// Mean time per call of `f` over `iterations` calls, maximized over ranks (valid on rank 0).
template <typename F>
duration time_max(F&& f, int iterations, v2::comm_view comm) {
    // Warm-up: allocates a cached window and lets MPI set up its collectives.
    for (int i = 0; i < 10; ++i) {
        f();
    }
    v2::barrier(comm);
    auto const start = v2::clock::now();
    for (int i = 0; i < iterations; ++i) {
        f();
    }
    duration local = (v2::clock::now() - start) / iterations;
    duration max{};
    v2::reduce(views::ref_single(local), views::ref_single(max), v2::ops::max<>{}, comm);
    return max;
}

template <typename Strategy>
timings measure(
    Strategy const& strategy, std::vector<int>& counts, std::vector<int>& data, int iterations, v2::comm_view comm
) {
    auto             sbuf = data | views::with_counts(counts) | views::auto_displs;
    std::vector<int> recv_counts(static_cast<std::size_t>(comm.size()));
    std::vector<int> recv;

    timings t;
    t.count_exchange = time_max(
        [&] { strategy(v2::comm_op::alltoallv{}, sbuf, std::span<int>(recv_counts), v2::handle(comm)); },
        iterations,
        comm
    );
    t.alltoallv = time_max(
        [&] {
            v2::alltoallv(
                sbuf,
                recv | views::auto_counts | views::with_count_exchange(strategy) | views::auto_displs | views::resize_v,
                comm
            );
        },
        iterations,
        comm
    );
    return t;
}

double microseconds(duration d) {
    return std::chrono::duration<double, std::micro>(d).count();
}
} // namespace

int main(int argc, char** argv) {
    v2::environment     env(argc, argv);
    v2::comm_view const world      = v2::comm_world();
    int const           rank       = world.rank();
    int const           size       = world.size();
    int const           degree     = std::min(argc > 1 ? std::atoi(argv[1]) : 8, size);
    int const           iterations = argc > 2 ? std::atoi(argv[2]) : 100;

    std::vector<int> counts(static_cast<std::size_t>(size), 0);
    for (int k = 1; k <= degree; ++k) {
        counts[static_cast<std::size_t>((rank + k) % size)] = 1;
    }
    std::vector<int> data(static_cast<std::size_t>(degree), rank);

    // Destroyed before env, which finalizes MPI: freeing the windows is collective.
    cx::one_sided_windows<cx::one_sided_sync::fence_t>    fence_windows;
    cx::one_sided_windows<cx::one_sided_sync::lock_all_t> lock_all_windows;

    struct row {
        std::string_view name;
        timings          t;
    };
    row const rows[] = {
        {"collective", measure(cx::collective{}, counts, data, iterations, world)},
        {"one_sided (fence)", measure(cx::one_sided(fence_windows), counts, data, iterations, world)},
        {"one_sided (lock_all)", measure(cx::one_sided(lock_all_windows), counts, data, iterations, world)},
    };

    if (rank == 0) {
        std::printf("p = %d, degree = %d, iterations = %d\n", size, degree, iterations);
        std::printf("%-22s %20s %20s\n", "strategy", "count exchange [us]", "alltoallv [us]");
        for (auto const& r: rows) {
            std::printf(
                "%-22.*s %20.2f %20.2f\n",
                static_cast<int>(r.name.size()),
                r.name.data(),
                microseconds(r.t.count_exchange),
                microseconds(r.t.alltoallv)
            );
        }
    }
    return 0;
}
