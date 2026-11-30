// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <cstddef>
#include <span>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamping/v2/collectives/allgatherv.hpp"
#include "kamping/v2/collectives/alltoallv.hpp"
#include "kamping/v2/count_exchange.hpp"
#include "kamping/v2/views.hpp"
#include "kamping/v2/views/auto_recv_v.hpp"

using namespace ::testing;
namespace v2    = kamping::v2;
namespace views = kamping::v2::views;

namespace {
/// Counts its calls and otherwise exchanges like the default strategy.
struct counting_exchange {
    int* calls;

    template <typename Op, typename SBuf>
    void operator()(Op op, SBuf const& sbuf, std::span<int> recv_counts, MPI_Comm comm) const {
        ++*calls;
        v2::count_exchange::collective{}(op, sbuf, recv_counts, comm);
    }
};

/// Supports alltoallv only.
struct alltoallv_only_exchange {
    template <typename SBuf>
    void operator()(v2::comm_op::alltoallv, SBuf const&, std::span<int>, MPI_Comm) const {}
};

/// A move-only strategy (e.g. one owning a window); counts its calls.
struct move_only_exchange {
    int* calls;
    explicit move_only_exchange(int* c) : calls(c) {}
    move_only_exchange(move_only_exchange const&)            = delete;
    move_only_exchange& operator=(move_only_exchange const&) = delete;
    move_only_exchange(move_only_exchange&&)                 = default;
    move_only_exchange& operator=(move_only_exchange&&)      = default;

    template <typename Op, typename SBuf>
    void operator()(Op op, SBuf const& sbuf, std::span<int> recv_counts, MPI_Comm comm) const {
        ++*calls;
        v2::count_exchange::collective{}(op, sbuf, recv_counts, comm);
    }
};

/// A buffer type "not owned" by the user that chooses its exchange through count_exchange_traits.
struct traits_buf {
    std::vector<int> data;
    std::vector<int> counts;
    std::vector<int> displs;
    int*             calls;

    void set_comm_size(int n) {
        counts.resize(static_cast<std::size_t>(n));
        displs.resize(static_cast<std::size_t>(n));
    }
    void commit_counts() {
        int offset = 0;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            displs[i] = offset;
            offset += counts[i];
        }
        data.resize(static_cast<std::size_t>(offset));
    }
    std::span<int> mpi_counts() {
        return counts;
    }
    std::span<int const> mpi_counts() const {
        return counts;
    }
    std::span<int const> mpi_displs() const {
        return displs;
    }
    int* mpi_ptr() {
        return data.data();
    }
    std::ptrdiff_t mpi_count() const {
        return static_cast<std::ptrdiff_t>(data.size());
    }
    MPI_Datatype mpi_type() const {
        return MPI_INT;
    }
};
} // namespace

template <>
struct kamping::v2::count_exchange_traits<traits_buf> {
    static counting_exchange count_exchange(traits_buf& buf) {
        return counting_exchange{buf.calls};
    }
};

using counts_t    = decltype(std::declval<std::vector<int>&>() | views::auto_counts);
using exchanged_t = decltype(std::declval<counts_t>() | views::with_count_exchange(counting_exchange{}));
using stacked_t   = decltype(std::declval<exchanged_t>() | views::auto_displs);
static_assert(v2::chooses_count_exchange<stacked_t>, "chosen by a member, forwarded through views");
static_assert(v2::chooses_count_exchange<traits_buf>, "chosen by count_exchange_traits");
static_assert(
    v2::chooses_count_exchange<decltype(std::declval<traits_buf&>() | views::with_type(MPI_INT))>,
    "a count_exchange_traits choice is forwarded through views"
);
static_assert(!v2::chooses_count_exchange<std::vector<int>>);
static_assert(v2::has_mpi_count_exchange<stacked_t>, "the chosen exchange is forwarded through views stacked on top");
static_assert(v2::deferred_recv_buf_v<stacked_t>);
static_assert(
    std::is_same_v<decltype(v2::count_exchange_of(std::declval<std::vector<int>&>())), v2::count_exchange::collective>
);
static_assert(v2::count_exchange_for<v2::count_exchange::collective, v2::comm_op::allgatherv, std::vector<int>>);
static_assert(!v2::count_exchange_for<alltoallv_only_exchange, v2::comm_op::allgatherv, std::vector<int>>);

class CountExchangeTest : public ::testing::Test {
protected:
    int rank = 0;
    int size = 0;

    void SetUp() override {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }

    /// Rank r sends r + 1 copies of r to every rank.
    std::vector<int> send_data() const {
        return std::vector<int>(static_cast<std::size_t>((rank + 1) * size), rank);
    }
    std::vector<int> send_counts() const {
        return std::vector<int>(static_cast<std::size_t>(size), rank + 1);
    }
    std::vector<int> expected() const {
        std::vector<int> result;
        for (int r = 0; r < size; ++r) {
            result.insert(result.end(), static_cast<std::size_t>(r + 1), r);
        }
        return result;
    }
};

TEST_F(CountExchangeTest, collective_strategy_alone) {
    auto             data   = send_data();
    auto             counts = send_counts();
    std::vector<int> recv_counts(static_cast<std::size_t>(size));
    v2::count_exchange::collective{}(
        v2::comm_op::alltoallv{},
        data | views::with_counts(counts) | views::auto_displs,
        recv_counts,
        MPI_COMM_WORLD
    );
    for (int r = 0; r < size; ++r) {
        EXPECT_EQ(recv_counts[static_cast<std::size_t>(r)], r + 1);
    }
}

TEST_F(CountExchangeTest, alltoallv_with_chosen_exchange_below_auto_displs) {
    auto             data   = send_data();
    auto             counts = send_counts();
    std::vector<int> recv;
    int              calls = 0;
    v2::alltoallv(
        data | views::with_counts(counts) | views::auto_displs,
        recv | views::auto_counts | views::with_count_exchange(counting_exchange{&calls}) | views::auto_displs
            | views::resize_v,
        MPI_COMM_WORLD
    );
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv, ElementsAreArray(expected()));
}

TEST_F(CountExchangeTest, alltoallv_with_chosen_exchange_on_auto_recv_v) {
    auto counts       = send_counts();
    int  calls        = 0;
    auto [send, recv] = v2::alltoallv(
        send_data() | views::with_counts(counts) | views::auto_displs,
        v2::auto_recv_v<int>() | views::with_count_exchange(counting_exchange{&calls}),
        MPI_COMM_WORLD
    );
    (void)send;
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv.underlying(), ElementsAreArray(expected()));
}

TEST_F(CountExchangeTest, allgatherv_with_chosen_exchange) {
    std::vector<int> local(static_cast<std::size_t>(rank + 1), rank);
    std::vector<int> recv;
    int              calls = 0;
    v2::allgatherv(
        local,
        recv | views::auto_counts | views::with_count_exchange(counting_exchange{&calls}) | views::auto_displs
            | views::resize_v,
        MPI_COMM_WORLD
    );
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv, ElementsAreArray(expected()));
}

TEST_F(CountExchangeTest, exchange_chosen_by_traits) {
    auto       data   = send_data();
    auto       counts = send_counts();
    int        calls  = 0;
    traits_buf recv{.data = {}, .counts = {}, .displs = {}, .calls = &calls};
    v2::alltoallv(data | views::with_counts(counts) | views::auto_displs, recv, MPI_COMM_WORLD);
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv.data, ElementsAreArray(expected()));
}

TEST_F(CountExchangeTest, exchange_chosen_by_traits_survives_wrapping) {
    auto       data   = send_data();
    auto       counts = send_counts();
    int        calls  = 0;
    traits_buf recv{.data = {}, .counts = {}, .displs = {}, .calls = &calls};
    v2::alltoallv(
        data | views::with_counts(counts) | views::auto_displs,
        recv | views::with_type(MPI_INT),
        MPI_COMM_WORLD
    );
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv.data, ElementsAreArray(expected()));
}

TEST_F(CountExchangeTest, move_only_strategy_is_moved_in) {
    auto             data   = send_data();
    auto             counts = send_counts();
    std::vector<int> recv;
    int              calls = 0;
    v2::alltoallv(
        data | views::with_counts(counts) | views::auto_displs,
        recv | views::auto_counts | views::with_count_exchange(move_only_exchange{&calls}) | views::auto_displs
            | views::resize_v,
        MPI_COMM_WORLD
    );
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv, ElementsAreArray(expected()));
}

TEST_F(CountExchangeTest, move_only_strategy_lvalue_is_borrowed) {
    auto               data   = send_data();
    auto               counts = send_counts();
    std::vector<int>   recv;
    int                calls = 0;
    move_only_exchange exchange{&calls};
    v2::alltoallv(
        data | views::with_counts(counts) | views::auto_displs,
        recv | views::auto_counts | views::with_count_exchange(exchange) | views::auto_displs | views::resize_v,
        MPI_COMM_WORLD
    );
    EXPECT_EQ(calls, 1);
    EXPECT_THAT(recv, ElementsAreArray(expected()));
}
