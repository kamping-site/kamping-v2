// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "dstl/grid_alltoallv.hpp"
#include "dstl/grid_comm.hpp"
#include "dstl/tags.hpp"
#include "kamping/v2/instrumentation.hpp"
#include "kamping/v2/views.hpp"
#include "kamping/v2/views/auto_recv_v.hpp"

using namespace ::testing;
namespace v2    = kamping::v2;
namespace views = kamping::v2::views;

namespace {
/// The regions begun so far, each indented by two spaces per enclosing region.
std::vector<std::string> regions;
std::size_t              depth = 0;

void begin_region(char const* name) {
    regions.push_back(std::string(2 * depth++, ' ') + name);
}

void end_region(char const*) {
    --depth;
}

/// Every rank sends one element, its rank, to every rank, on a grid with two dimensions.
class GridAlltoallvInstrumentationTest : public Test {
protected:
    void SetUp() override {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        auto const n = static_cast<std::size_t>(size);
        data.assign(n, rank);
        counts.assign(n, 1);
        displs.resize(n);
        std::iota(displs.begin(), displs.end(), 0);
        regions.clear();
        depth                             = 0;
        v2::instrumentation::active_hooks = {begin_region, end_region};
    }

    void TearDown() override {
        v2::instrumentation::active_hooks = {};
        EXPECT_EQ(depth, 0u);
    }

    auto send_buf() const {
        return data | views::with_counts(counts) | views::with_displs(displs);
    }

    std::vector<std::size_t> dims() const {
        return {static_cast<std::size_t>(size), 1};
    }

    int              rank = 0;
    int              size = 0;
    std::vector<int> data;
    std::vector<int> counts;
    std::vector<int> displs;
};
} // namespace

TEST_F(GridAlltoallvInstrumentationTest, unordered) {
    dstl::grid_comm  grid{v2::comm_view{MPI_COMM_WORLD}, dims()};
    std::vector<int> received;
    regions.clear();
    dstl::grid_alltoallv(send_buf(), received | views::resize, grid);

    EXPECT_THAT(received, UnorderedElementsAreArray(displs));
    EXPECT_THAT(
        regions,
        ElementsAre(
            "dstl.grid_alltoallv",
            "  dstl.pack",
            "  dstl.phase_0",
            "    kamping.alltoall",
            "      kamping.infer",
            "    kamping.alltoallv",
            "      kamping.infer",
            "    dstl.rebin",
            "  dstl.phase_1",
            "    kamping.alltoall",
            "      kamping.infer",
            "    kamping.alltoallv",
            "      kamping.infer",
            "      kamping.resize"
        )
    );
}

TEST_F(GridAlltoallvInstrumentationTest, ordered_by_source) {
    dstl::grid_comm grid{v2::comm_view{MPI_COMM_WORLD}, dims()};
    regions.clear();
    auto res = dstl::grid_alltoallv(send_buf(), v2::auto_recv_v<int>(), grid, dstl::layout::ordered_by_source{});

    EXPECT_TRUE(std::ranges::equal(res.recv, displs));
    // How often the receive buffer's views do their work while it is filled is up to them.
    std::erase_if(regions, [](std::string const& region) {
        return region.ends_with("kamping.displs") || region.ends_with("kamping.resize");
    });
    EXPECT_THAT(
        regions,
        ElementsAre(
            "dstl.grid_alltoallv",
            "  dstl.pack",
            "  dstl.phase_0",
            "    kamping.alltoall",
            "      kamping.infer",
            "    kamping.alltoallv",
            "      kamping.infer",
            "    dstl.source_labels",
            "      kamping.alltoallv",
            "        kamping.infer",
            "    dstl.rebin",
            "  dstl.phase_1",
            "    kamping.alltoall",
            "      kamping.infer",
            "    kamping.alltoallv",
            "      kamping.infer",
            "    dstl.source_labels",
            "      kamping.alltoallv",
            "        kamping.infer",
            "    dstl.reorder_by_source"
        )
    );
}

TEST(GridPhaseRegionName, numbers_dimensions_up_to_the_table_size) {
    EXPECT_STREQ(dstl::detail::phase_region_name(0), "dstl.phase_0");
    EXPECT_STREQ(dstl::detail::phase_region_name(7), "dstl.phase_7");
    EXPECT_STREQ(dstl::detail::phase_region_name(8), "dstl.phase_8+");
    EXPECT_STREQ(dstl::detail::phase_region_name(100), "dstl.phase_8+");
}
