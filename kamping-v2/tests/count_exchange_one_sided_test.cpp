// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamping/v2/collectives/alltoallv.hpp"
#include "kamping/v2/count_exchange.hpp"
#include "kamping/v2/count_exchange_one_sided.hpp"
#include "kamping/v2/views.hpp"
#include "kamping/v2/views/auto_recv_v.hpp"

using namespace ::testing;
namespace v2    = kamping::v2;
namespace views = kamping::v2::views;
namespace cx    = kamping::v2::count_exchange;

static_assert(std::is_same_v<decltype(cx::one_sided_windows{}), cx::one_sided_windows<cx::one_sided_sync::fence_t>>);
static_assert(std::is_same_v<
              decltype(cx::one_sided(std::declval<cx::one_sided_windows<>&>())),
              cx::one_sided<cx::one_sided_sync::fence_t>>);
static_assert(std::is_same_v<
              decltype(cx::one_sided(std::declval<cx::one_sided_windows<cx::one_sided_sync::lock_all_t>&>())),
              cx::one_sided<cx::one_sided_sync::lock_all_t>>);
static_assert(!std::is_default_constructible_v<cx::one_sided<>>, "no form that allocates a window per exchange");
static_assert(!v2::count_exchange_for<cx::one_sided<>, v2::comm_op::allgatherv, std::vector<int>>, "alltoallv only");

namespace {
/// Rank r sends ((r + d + round) % 3) elements to rank d, so a third of the counts are zero and the pattern changes
/// from round to round.
std::vector<int> send_counts(int rank, int size, int round) {
    std::vector<int> counts(static_cast<std::size_t>(size));
    for (int d = 0; d < size; ++d) {
        counts[static_cast<std::size_t>(d)] = (rank + d + round) % 3;
    }
    return counts;
}

std::vector<int> expected_recv_counts(int rank, int size, int round) {
    std::vector<int> counts(static_cast<std::size_t>(size));
    for (int s = 0; s < size; ++s) {
        counts[static_cast<std::size_t>(s)] = (s + rank + round) % 3;
    }
    return counts;
}
} // namespace

template <typename Sync>
class CountExchangeOneSidedTest : public ::testing::Test {
protected:
    MPI_Comm comm = MPI_COMM_WORLD;
    int      rank = 0;
    int      size = 0;

    void SetUp() override {
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
    }

    /// Runs an alltoallv whose counts are exchanged with `strategy`, and checks the counts and the data.
    template <typename Strategy>
    void run_alltoallv(Strategy strategy, int round, MPI_Comm c) {
        int r = 0, p = 0;
        MPI_Comm_rank(c, &r);
        MPI_Comm_size(c, &p);
        auto             counts = send_counts(r, p, round);
        std::vector<int> data;
        for (int d = 0; d < p; ++d) {
            data.insert(data.end(), static_cast<std::size_t>(counts[static_cast<std::size_t>(d)]), r);
        }
        std::vector<int> recv;
        std::vector<int> recv_counts;
        v2::alltoallv(
            data | views::with_counts(counts) | views::auto_displs,
            recv | views::auto_counts(v2::resize, recv_counts) | views::with_count_exchange(strategy)
                | views::auto_displs | views::resize_v,
            c
        );
        auto const expected_counts = expected_recv_counts(r, p, round);
        EXPECT_THAT(recv_counts, ElementsAreArray(expected_counts));
        std::vector<int> expected;
        for (int s = 0; s < p; ++s) {
            expected.insert(expected.end(), static_cast<std::size_t>(expected_counts[static_cast<std::size_t>(s)]), s);
        }
        EXPECT_THAT(recv, ElementsAreArray(expected));
    }
};

using sync_types = Types<cx::one_sided_sync::fence_t, cx::one_sided_sync::lock_all_t>;
TYPED_TEST_SUITE(CountExchangeOneSidedTest, sync_types);

TYPED_TEST(CountExchangeOneSidedTest, window_reused_across_exchanges) {
    cx::one_sided_windows<TypeParam> windows;
    // Several rounds with changing counts: slots must be cleared (fence) or alternate correctly (lock_all).
    for (int round = 0; round < 5; ++round) {
        this->run_alltoallv(cx::one_sided(windows), round, this->comm);
    }
}

TYPED_TEST(CountExchangeOneSidedTest, one_window_per_communicator) {
    cx::one_sided_windows<TypeParam> windows;
    MPI_Comm                         halves = MPI_COMM_NULL;
    MPI_Comm_split(this->comm, this->rank % 2, this->rank, &halves);
    for (int round = 0; round < 3; ++round) {
        this->run_alltoallv(cx::one_sided(windows), round, this->comm);
        this->run_alltoallv(cx::one_sided(windows), round, halves);
    }
    // Windows on `halves` are freed with the communicator, collectively.
    MPI_Comm_free(&halves);
    this->run_alltoallv(cx::one_sided(windows), 0, this->comm);
}

TYPED_TEST(CountExchangeOneSidedTest, strategy_alone_matches_collective) {
    cx::one_sided_windows<TypeParam> windows;
    auto                             counts = send_counts(this->rank, this->size, 1);
    std::vector<int>                 data(static_cast<std::size_t>(std::accumulate(counts.begin(), counts.end(), 0)));
    auto                             sbuf = data | views::with_counts(counts) | views::auto_displs;
    std::vector<int>                 via_one_sided(static_cast<std::size_t>(this->size), -1);
    std::vector<int>                 via_collective(static_cast<std::size_t>(this->size), -1);
    auto const                       exchange = cx::one_sided(windows);
    exchange(v2::comm_op::alltoallv{}, sbuf, via_one_sided, this->comm);
    cx::collective{}(v2::comm_op::alltoallv{}, sbuf, via_collective, this->comm);
    EXPECT_EQ(via_one_sided, via_collective);
}
