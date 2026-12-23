// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "kamping/v2/buffer.hpp"
#include "kamping/v2/collectives/bcast.hpp"
#include "kamping/v2/comm.hpp"
#include "kamping/v2/views.hpp"

namespace v2    = kamping::v2;
namespace views = kamping::v2::views;

namespace {
// The message of a root; later roots send more elements than earlier ones.
std::vector<int> message(int root) {
    return std::vector<int>(static_cast<std::size_t>(3 + 2 * root), root);
}
} // namespace

TEST(BcastTest, KnownSize) {
    v2::comm_view    comm{MPI_COMM_WORLD};
    std::vector<int> buf(3, comm.rank() == 0 ? 7 : 0);
    v2::bcast(buf, 0, comm);
    EXPECT_EQ(buf, (std::vector<int>{7, 7, 7}));
}

TEST(BcastTest, ResizesOnNonRootRanks) {
    v2::comm_view    comm{MPI_COMM_WORLD};
    std::vector<int> buf;
    if (comm.rank() == 0) {
        buf = message(0);
    }
    v2::bcast(buf | views::resize, 0, comm);
    EXPECT_EQ(buf, message(0));
}

// A named view keeps the count of the last receive. A rank that becomes root must send its current data instead.
TEST(BcastTest, RotatingRootWithNamedResizeView) {
    v2::comm_view    comm{MPI_COMM_WORLD};
    std::vector<int> buf;
    auto             view = buf | views::resize;
    for (int root = 0; root < comm.size(); ++root) {
        if (comm.rank() == root) {
            buf = message(root);
        }
        v2::bcast(view, root, comm);
        EXPECT_EQ(buf, message(root));
        EXPECT_EQ(v2::count(view), static_cast<std::ptrdiff_t>(message(root).size()));
    }
}

TEST(BcastTest, RotatingRootWithViewOnTopOfResize) {
    v2::comm_view    comm{MPI_COMM_WORLD};
    std::vector<int> buf;
    auto             view = buf | views::resize | views::with_type(MPI_INT);
    for (int root = 0; root < comm.size(); ++root) {
        if (comm.rank() == root) {
            buf = message(root);
        }
        v2::bcast(view, root, comm);
        EXPECT_EQ(buf, message(root));
    }
}

// The count stated below resize holds on the root, also if the rank received before.
TEST(BcastTest, RootSendsCountStatedBelowResize) {
    v2::comm_view    comm{MPI_COMM_WORLD};
    std::vector<int> buf(5, comm.rank());
    auto             view = buf | views::with_count(2) | views::resize;
    for (int root = 0; root < comm.size(); ++root) {
        if (comm.rank() == root) {
            buf.assign(5, root);
        }
        v2::bcast(view, root, comm);
        if (comm.rank() != root) {
            EXPECT_EQ(buf, (std::vector<int>{root, root}));
        }
    }
}
