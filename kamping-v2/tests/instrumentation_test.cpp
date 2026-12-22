// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamping/v2/collectives/alltoallv.hpp"
#include "kamping/v2/instrumentation.hpp"
#include "kamping/v2/views.hpp"
#include "kamping/v2/views/auto_recv_v.hpp"

using namespace ::testing;
namespace v2    = kamping::v2;
namespace views = kamping::v2::views;

namespace {
std::vector<std::string> events;

void record_begin(char const* name) {
    events.push_back(std::string("+") + name);
}

void record_end(char const* name) {
    events.push_back(std::string("-") + name);
}

struct throwing_exchange {
    template <typename Op, typename SBuf>
    void operator()(Op, SBuf const&, std::span<int>, MPI_Comm) const {
        throw std::runtime_error("count exchange failed");
    }
};

/// Every rank sends one element, its rank, to every rank.
class InstrumentationTest : public Test {
protected:
    void SetUp() override {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        auto const n = static_cast<std::size_t>(size);
        data.assign(n, rank);
        counts.assign(n, 1);
        displs.resize(n);
        std::iota(displs.begin(), displs.end(), 0);
        expected = displs;
        events.clear();
        v2::instrumentation::active_hooks = {record_begin, record_end};
    }

    void TearDown() override {
        v2::instrumentation::active_hooks = {};
    }

    // The displacements are given, so that all kamping.displs regions come from the receive buffer.
    auto send_buf() const {
        return data | views::with_counts(counts) | views::with_displs(displs);
    }

    int              rank = 0;
    int              size = 0;
    std::vector<int> data;
    std::vector<int> counts;
    std::vector<int> displs;
    std::vector<int> expected;
};
} // namespace

TEST_F(InstrumentationTest, alltoallv_with_deferred_counts_reports_all_stages) {
    std::vector<int> received;
    v2::alltoallv(send_buf(), received | views::auto_counts() | views::auto_displs() | views::resize_v, MPI_COMM_WORLD);

    EXPECT_EQ(received, expected);
    EXPECT_THAT(
        events,
        ElementsAre(
            "+kamping.alltoallv",
            "+kamping.infer",
            "+kamping.count_exchange",
            "-kamping.count_exchange",
            "-kamping.infer",
            "+kamping.displs",
            "-kamping.displs",
            "+kamping.resize",
            "-kamping.resize",
            "-kamping.alltoallv"
        )
    );
}

TEST_F(InstrumentationTest, alltoallv_with_known_counts_reports_only_the_stages_that_run) {
    std::vector<int> received(data.size());
    v2::alltoallv(send_buf(), received | views::with_counts(counts) | views::with_displs(displs), MPI_COMM_WORLD);

    EXPECT_EQ(received, expected);
    EXPECT_THAT(events, ElementsAre("+kamping.alltoallv", "+kamping.infer", "-kamping.infer", "-kamping.alltoallv"));
}

TEST_F(InstrumentationTest, regions_end_when_an_operation_throws) {
    std::vector<int> received;
    EXPECT_THROW(
        v2::alltoallv(
            send_buf(),
            received | views::auto_counts() | views::with_count_exchange(throwing_exchange{}) | views::auto_displs()
                | views::resize_v,
            MPI_COMM_WORLD
        ),
        std::runtime_error
    );
    EXPECT_THAT(
        events,
        ElementsAre(
            "+kamping.alltoallv",
            "+kamping.infer",
            "+kamping.count_exchange",
            "-kamping.count_exchange",
            "-kamping.infer",
            "-kamping.alltoallv"
        )
    );
}

TEST_F(InstrumentationTest, no_hooks) {
    v2::instrumentation::active_hooks = {};
    std::vector<int> received;
    v2::alltoallv(send_buf(), received | views::auto_counts() | views::auto_displs() | views::resize_v, MPI_COMM_WORLD);

    EXPECT_EQ(received, expected);
    EXPECT_THAT(events, IsEmpty());
}

TEST_F(InstrumentationTest, hooks_changed_inside_a_region) {
    {
        KAMPING_V2_REGION("removed inside");
        v2::instrumentation::active_hooks = {};
    }
    {
        KAMPING_V2_REGION("installed inside");
        v2::instrumentation::active_hooks = {record_begin, record_end};
    }
    EXPECT_THAT(events, ElementsAre("+removed inside", "-removed inside"));
}
