// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

// Each scenario uses a view whose count, or whose counts and displacements, no longer match the container, and must
// fail an assertion. Every scenario runs as its own process (see CMakeLists.txt): the test passes if the message of the
// assertion is printed, and fails if "NOT DETECTED" is printed. "valid_buffers" is the control.

#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

#include <mpi.h>

#include "kamping/v2.hpp"
#include "kamping/v2/kassert.hpp"

namespace v2    = kamping::v2;
namespace views = kamping::v2::views;

namespace {

void alltoallv_send() {
    std::vector<int> data(2), counts{3};
    v2::alltoallv(data | views::with_counts(counts) | views::auto_displs, v2::auto_recv_v<int>(), MPI_COMM_WORLD);
}

void alltoallv_receive() {
    std::vector<int> data(3), counts{3}, recv(3), displs{1};
    v2::alltoallv(
        data | views::with_counts(counts) | views::auto_displs,
        recv | views::with_counts(counts) | views::with_displs(displs),
        MPI_COMM_WORLD
    );
}

void allgatherv_receive() {
    std::vector<int> data(3), recv(2);
    v2::allgatherv(data, recv | views::auto_counts | views::auto_displs, MPI_COMM_WORLD);
}

void gatherv_receive() {
    std::vector<int> data(3), recv(2);
    v2::gatherv(data, recv | views::auto_counts | views::auto_displs, 0, MPI_COMM_WORLD);
}

void scatterv_send() {
    std::vector<int> data(3), counts{3}, displs{-1}, recv;
    v2::scatterv(
        data | views::with_counts(counts) | views::with_displs(displs),
        recv | views::resize,
        0,
        MPI_COMM_WORLD
    );
}

// A column of a row-major n x n matrix, resized so that the next entry is the next column.
v2::datatype column_type(int n) {
    return v2::type_create_resized(v2::type_vector(n, 1, n, MPI_INT), 0, sizeof(int)).commit();
}

void derived_type() {
    // Displacement and count are smaller than the size, but column 4 does not exist: its last element is out of bounds.
    std::vector<int> matrix(16), recv(16), counts{1}, displs{4};
    auto const       column = column_type(4);
    v2::alltoallv(
        matrix | views::with_type(column) | views::with_counts(counts) | views::with_displs(displs),
        recv | views::with_type(column) | views::with_counts(counts) | views::auto_displs,
        MPI_COMM_WORLD
    );
}

void bytes() {
    std::vector<double> data(1), recv(2);
    std::vector<int>    counts{9};
    v2::alltoallv(
        data | views::with_type(MPI_BYTE) | views::with_counts(counts) | views::auto_displs,
        recv | views::with_type(MPI_BYTE) | views::with_counts(counts) | views::auto_displs,
        MPI_COMM_WORLD
    );
}

void valid_buffers() {
    // An empty block may have any displacement, and the container may be larger.
    std::vector<int> data(5), no_elements{0}, outside{100}, three{3}, two{2};
    v2::alltoallv(
        data | views::with_counts(no_elements) | views::with_displs(outside),
        data | views::with_counts(no_elements) | views::with_displs(outside),
        MPI_COMM_WORLD
    );
    std::vector<int> recv(5);
    v2::alltoallv(
        data | views::with_counts(three) | views::with_displs(two),
        recv | views::with_counts(three) | views::with_displs(two),
        MPI_COMM_WORLD
    );

    // Counts in units of another datatype: one double as eight bytes.
    std::vector<double> real(1), real_recv(1);
    std::vector<int>    bytes{static_cast<int>(sizeof(double))};
    v2::alltoallv(
        real | views::with_type(MPI_BYTE) | views::with_counts(bytes) | views::auto_displs,
        real_recv | views::with_type(MPI_BYTE) | views::with_counts(bytes) | views::auto_displs,
        MPI_COMM_WORLD
    );

    // All columns of a matrix, and only the last one.
    std::vector<int> matrix(16), matrix_recv(16), columns{4}, one{1}, last{3};
    auto const       column = column_type(4);
    v2::alltoallv(
        matrix | views::with_type(column) | views::with_counts(columns) | views::auto_displs,
        matrix_recv | views::with_type(column) | views::with_counts(columns) | views::auto_displs,
        MPI_COMM_WORLD
    );
    v2::alltoallv(
        matrix | views::with_type(column) | views::with_counts(one) | views::with_displs(last),
        matrix_recv | views::with_type(column) | views::with_counts(one) | views::with_displs(last),
        MPI_COMM_WORLD
    );

    // Counts and displacements beyond the size of the communicator are ignored.
    std::vector<int> more_counts{3, 1000}, more_displs{0, 1000};
    v2::alltoallv(
        data | views::with_counts(more_counts) | views::with_displs(more_displs),
        recv | views::with_counts(more_counts) | views::with_displs(more_displs),
        MPI_COMM_WORLD
    );

    // A span may be part of a larger array, which the operation may use.
    std::vector<int> before{-2};
    v2::alltoallv(
        std::span(data).subspan(2) | views::with_counts(three) | views::with_displs(before),
        recv | views::with_counts(three) | views::auto_displs,
        MPI_COMM_WORLD
    );

    // Views that size or fill the buffer themselves.
    std::vector<int> small;
    v2::allgatherv(data, small | views::auto_counts | views::auto_displs | views::resize_v, MPI_COMM_WORLD);
    std::vector<int> deferred, zero{0};
    auto             resized = deferred | views::resize;
    resized.set_recv_count(3); // resized when its data is accessed
    v2::alltoallv(
        data | views::with_counts(three) | views::auto_displs,
        v2::ref_view(resized) | views::with_counts(three) | views::with_displs(zero),
        MPI_COMM_WORLD
    );
    std::vector<std::vector<int>> per_rank{{1, 2, 3}};
    v2::alltoallv(per_rank | views::flatten_v(), v2::auto_recv_v<int>(), MPI_COMM_WORLD);
}

struct scenario {
    char const* name;
    void (*run)();
};

constexpr scenario scenarios[] = {
    {"derived_type", derived_type},
    {"bytes", bytes},
    {"alltoallv_send", alltoallv_send},
    {"alltoallv_receive", alltoallv_receive},
    {"allgatherv_receive", allgatherv_receive},
    {"gatherv_receive", gatherv_receive},
    {"scatterv_send", scatterv_send},
};

} // namespace

int main(int argc, char** argv) {
    constexpr bool assertions_enabled = KAMPING_V2_ASSERT_ASSERTION_LEVEL >= KAMPING_V2_ASSERT_ASSERTION_LEVEL_NORMAL;
    if (argc != 2) {
        return 1;
    }
    MPI_Init(&argc, &argv);
    if (std::strcmp(argv[1], "valid_buffers") == 0) {
        valid_buffers();
        std::puts("CONTROL OK");
    }
    for (auto const& s: scenarios) {
        if (std::strcmp(argv[1], s.name) == 0) {
            if (assertions_enabled) {
                s.run();
                std::puts("NOT DETECTED");
            } else {
                std::puts("ASSERTIONS DISABLED");
            }
        }
    }
    MPI_Finalize();
}
