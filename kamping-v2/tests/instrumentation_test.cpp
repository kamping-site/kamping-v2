// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamping/v2/collectives.hpp"
#include "kamping/v2/instrumentation.hpp"
#include "kamping/v2/p2p.hpp"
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
    /// The names of the regions begun since the last call, in order.
    static std::vector<std::string> begun() {
        std::vector<std::string> names;
        for (auto const& event: events) {
            if (event.front() == '+') {
                names.push_back(event.substr(1));
            }
        }
        events.clear();
        return names;
    }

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

TEST_F(InstrumentationTest, flatten_is_reported_where_the_send_buffer_is_first_read) {
    std::vector<std::vector<int>> const nested(data.size(), std::vector<int>{rank});

    // Known receive counts: flattened for the MPI call.
    std::vector<int> received(data.size());
    v2::alltoallv(
        nested | views::flatten_v(),
        received | views::with_counts(counts) | views::with_displs(displs),
        MPI_COMM_WORLD
    );
    EXPECT_EQ(received, expected);
    EXPECT_THAT(
        events,
        ElementsAre(
            "+kamping.alltoallv",
            "+kamping.infer",
            "-kamping.infer",
            "+kamping.flatten",
            "-kamping.flatten",
            "-kamping.alltoallv"
        )
    );
    events.clear();

    // Deferred receive counts: flattened when the count exchange reads the send counts.
    v2::alltoallv(
        nested | views::flatten_v(),
        received | views::auto_counts() | views::auto_displs() | views::resize_v,
        MPI_COMM_WORLD
    );
    EXPECT_EQ(received, expected);
    EXPECT_THAT(
        events,
        ElementsAre(
            "+kamping.alltoallv",
            "+kamping.infer",
            "+kamping.count_exchange",
            "+kamping.flatten",
            "-kamping.flatten",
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

TEST_F(InstrumentationTest, collectives_report_one_region_each) {
    std::vector<int> const one{rank};
    std::vector<int>       out;
    auto const             plain = [](std::string const& op) {
        return ElementsAre("kamping." + op, "kamping.infer");
    };
    auto const sized = [](std::string const& op) {
        return ElementsAre("kamping." + op, "kamping.infer", "kamping.resize");
    };
    // Rooted at 0: only the root resizes.
    bool const root = rank == 0;

    v2::allgather(one, out | views::resize, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), sized("allgather"));
    v2::alltoall(data, out | views::resize, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), sized("alltoall"));
    v2::allreduce(one, out | views::resize, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), sized("allreduce"));
    v2::scan(one, out | views::resize, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), sized("scan"));
    v2::exscan(one, out | views::resize, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), sized("exscan"));
    v2::bcast(std::vector<int>{0}, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), plain("bcast"));

    std::vector<int> at_root;
    v2::reduce(one, at_root | views::resize, std::plus<>{}, 0, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), root ? Matcher<std::vector<std::string>>(sized("reduce")) : plain("reduce"));
    v2::gather(one, at_root | views::resize, 0, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), root ? Matcher<std::vector<std::string>>(sized("gather")) : plain("gather"));

    v2::allgatherv(one, out | views::auto_counts() | views::auto_displs() | views::resize_v, MPI_COMM_WORLD);
    EXPECT_THAT(
        begun(),
        ElementsAre("kamping.allgatherv", "kamping.infer", "kamping.count_exchange", "kamping.displs", "kamping.resize")
    );
    v2::gatherv(one, out | views::with_counts(counts) | views::with_displs(displs), 0, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), plain("gatherv"));
    v2::scatterv(send_buf(), std::vector<int>(1), 0, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), plain("scatterv"));
    v2::scatter(data, std::vector<int>(1), 0, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), plain("scatter"));
}

TEST_F(InstrumentationTest, point_to_point_reports_one_region_per_call) {
    std::vector<int> const one{rank};
    int const              next = (rank + 1) % size;
    int const              prev = (rank + size - 1) % size;
    std::vector<int>       in;

    // Each call goes through an overload that forwards to another one, which must not report a second region.
    auto pending = v2::isend(one, next, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), ElementsAre("kamping.isend"));
    v2::recv(in | views::resize, prev, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), ElementsAre("kamping.recv", "kamping.infer", "kamping.probe", "kamping.resize"));
    pending.wait();
    EXPECT_THAT(in, ElementsAre(prev));

    auto receiving = v2::irecv(std::vector<int>(1), prev, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), ElementsAre("kamping.irecv", "kamping.infer"));
    v2::send(one, next, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), ElementsAre("kamping.send"));
    receiving.wait();

    pending = v2::isend(one, next, MPI_COMM_WORLD);
    events.clear();
    v2::mrecv(in | views::resize, v2::mprobe(prev, MPI_COMM_WORLD));
    EXPECT_THAT(begun(), ElementsAre("kamping.mrecv", "kamping.infer", "kamping.resize"));
    pending.wait();

    pending = v2::isend(one, next, MPI_COMM_WORLD);
    events.clear();
    auto matched = v2::imrecv(std::vector<int>(1), v2::mprobe(prev, MPI_COMM_WORLD));
    EXPECT_THAT(begun(), ElementsAre("kamping.imrecv", "kamping.infer"));
    matched.wait();
    pending.wait();

    v2::sendrecv(one, next, in | views::resize, prev, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), ElementsAre("kamping.sendrecv", "kamping.infer", "kamping.resize"));
    v2::sendrecv_replace(std::vector<int>{rank}, next, prev, MPI_COMM_WORLD);
    EXPECT_THAT(begun(), ElementsAre("kamping.sendrecv_replace", "kamping.infer"));
#if MPI_VERSION >= 4
    v2::isendrecv(one, next, std::vector<int>(1), prev, MPI_COMM_WORLD).wait();
    EXPECT_THAT(begun(), ElementsAre("kamping.isendrecv", "kamping.infer"));
#endif
}
