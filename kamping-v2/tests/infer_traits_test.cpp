// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamping/v2/collectives/allgatherv.hpp"
#include "kamping/v2/comm_op.hpp"
#include "kamping/v2/infer.hpp"
#include "kamping/v2/views.hpp"

using namespace ::testing;
namespace v2    = kamping::v2;
namespace views = kamping::v2::views;

namespace custom {
/// A container type whose receive buffers get extra metadata handling, wherever they appear in a view stack.
struct tracked_vector : std::vector<int> {};

/// A buffer whose bottom container is a tracked_vector.
template <typename B>
concept wraps_tracked_vector = requires(B& b) {
    { b.underlying() } -> std::same_as<tracked_vector&>;
};

inline int g_tracked_infer_calls = 0;
} // namespace custom

/// A family of receive buffers, selected by a constrained partial specialization: does its own work, then the default.
template <typename SBuf, custom::wraps_tracked_vector RBuf>
struct kamping::v2::infer_traits<kamping::v2::comm_op::allgatherv, SBuf, RBuf> {
    static void infer(SBuf const& sbuf, RBuf& rbuf, MPI_Comm comm) {
        ++custom::g_tracked_infer_calls;
        kamping::v2::default_infer(kamping::v2::comm_op::allgatherv{}, sbuf, rbuf, comm);
    }
};

using tracked_stack_t =
    decltype(std::declval<custom::tracked_vector&>() | views::auto_counts | views::auto_displs | views::resize_v);
static_assert(custom::wraps_tracked_vector<tracked_stack_t>);
static_assert(
    std::is_same_v<
        decltype(v2::detail::select_infer_traits<
                 v2::comm_op::allgatherv,
                 std::tuple<std::vector<int>&, tracked_stack_t&, MPI_Comm>>(std::make_index_sequence<2>{})),
        v2::infer_traits<v2::comm_op::allgatherv, std::vector<int>, tracked_stack_t>>,
    "infer() selects infer_traits by the operation and its buffer types"
);

class InferTraitsTest : public ::testing::Test {
protected:
    int rank = 0;
    int size = 0;

    void SetUp() override {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        custom::g_tracked_infer_calls = 0;
    }

    std::vector<int> expected() const {
        std::vector<int> result;
        for (int r = 0; r < size; ++r) {
            result.insert(result.end(), static_cast<std::size_t>(r + 1), r);
        }
        return result;
    }
};

TEST_F(InferTraitsTest, partial_specialization_matches_through_views_and_extends_default) {
    std::vector<int>       local(static_cast<std::size_t>(rank + 1), rank);
    custom::tracked_vector recv;
    v2::allgatherv(local, recv | views::auto_counts | views::auto_displs | views::resize_v, MPI_COMM_WORLD);
    EXPECT_EQ(custom::g_tracked_infer_calls, 1);
    EXPECT_THAT(recv, ElementsAreArray(expected()));
}

TEST_F(InferTraitsTest, other_buffers_use_the_default) {
    std::vector<int> local(static_cast<std::size_t>(rank + 1), rank);
    std::vector<int> recv;
    v2::allgatherv(local, recv | views::auto_counts | views::auto_displs | views::resize_v, MPI_COMM_WORLD);
    EXPECT_EQ(custom::g_tracked_infer_calls, 0);
    EXPECT_THAT(recv, ElementsAreArray(expected()));
}
