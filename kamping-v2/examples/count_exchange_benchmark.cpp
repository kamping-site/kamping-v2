// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

// Compares count exchange strategies for alltoallv with deferred receive counts: the default MPI_Alltoall of the
// counts (count_exchange::collective) and the one-sided exchange (count_exchange::rma) with fence and lock_all
// synchronization.
//
// Each rank sends one element to each of its `degree` successors (rank + 1, ..., rank + degree, modulo p), so all but
// `degree` of its p counts are zero. For each strategy, the benchmark reports the time of the count exchange alone and
// of a whole alltoallv using it, as the maximum over ranks of the mean over `iterations` runs.
//
// Usage: mpirun -n <p> benchmark_v2_count_exchange [degree = 8] [iterations = 100]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>

#include <mpi.h>

#include "kamping/v2/collectives/alltoallv.hpp"
#include "kamping/v2/count_exchange.hpp"
#include "kamping/v2/count_exchange_rma.hpp"
#include "kamping/v2/views.hpp"

namespace v2    = kamping::v2;
namespace views = kamping::v2::views;
namespace cx    = kamping::v2::count_exchange;

namespace {
struct timings {
    double count_exchange = 0;
    double alltoallv      = 0;
};

/// Mean time per call of `f` over `iterations` calls, maximized over ranks.
template <typename F>
double time_max(F&& f, int iterations, MPI_Comm comm) {
    // Warm-up: allocates a cached window and lets MPI set up its collectives.
    for (int i = 0; i < 10; ++i) {
        f();
    }
    MPI_Barrier(comm);
    double const start = MPI_Wtime();
    for (int i = 0; i < iterations; ++i) {
        f();
    }
    double local = (MPI_Wtime() - start) / iterations;
    double max   = 0;
    MPI_Reduce(&local, &max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    return max;
}

template <typename Strategy>
timings
measure(Strategy const& strategy, std::vector<int>& counts, std::vector<int>& data, int iterations, MPI_Comm comm) {
    int size = 0;
    MPI_Comm_size(comm, &size);
    auto             sbuf = data | views::with_counts(counts) | views::auto_displs;
    std::vector<int> recv_counts(static_cast<std::size_t>(size));
    std::vector<int> recv;

    timings t;
    t.count_exchange = time_max(
        [&] { strategy(v2::comm_op::alltoallv{}, sbuf, std::span<int>(recv_counts), comm); },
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
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    {
        MPI_Comm comm = MPI_COMM_WORLD;
        int      rank = 0;
        int      size = 0;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        int const degree     = std::min(argc > 1 ? std::atoi(argv[1]) : 8, size);
        int const iterations = argc > 2 ? std::atoi(argv[2]) : 100;

        std::vector<int> counts(static_cast<std::size_t>(size), 0);
        for (int k = 1; k <= degree; ++k) {
            counts[static_cast<std::size_t>((rank + k) % size)] = 1;
        }
        std::vector<int> data(static_cast<std::size_t>(degree), rank);

        cx::rma_cache<cx::rma_sync::fence_t>    fence_windows;
        cx::rma_cache<cx::rma_sync::lock_all_t> lock_all_windows;

        struct row {
            std::string_view name;
            timings          t;
        };
        row const rows[] = {
            {"collective", measure(cx::collective{}, counts, data, iterations, comm)},
            {"rma (fence)", measure(cx::rma(fence_windows), counts, data, iterations, comm)},
            {"rma (lock_all)", measure(cx::rma(lock_all_windows), counts, data, iterations, comm)},
        };

        if (rank == 0) {
            std::printf("p = %d, degree = %d, iterations = %d\n", size, degree, iterations);
            std::printf("%-16s %20s %20s\n", "strategy", "count exchange [us]", "alltoallv [us]");
            for (auto const& r: rows) {
                std::printf(
                    "%-16.*s %20.2f %20.2f\n",
                    static_cast<int>(r.name.size()),
                    r.name.data(),
                    r.t.count_exchange * 1e6,
                    r.t.alltoallv * 1e6
                );
            }
        }
    }
    MPI_Finalize();
    return 0;
}
