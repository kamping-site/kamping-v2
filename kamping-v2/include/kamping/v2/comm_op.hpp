// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

/// @file
/// Operation tags for infer() (see infer.hpp).
///
/// Each `kamping::v2::` wrapper calls `kamping::v2::infer(comm_op::<operation>{}, ...)` before issuing its MPI call.
/// The tag and the types of the operation's first `buffer_count` arguments (its buffers) select `infer_traits`. Count
/// exchange strategies are also called with the tag (see count_exchange.hpp). Tags are types rather than enumerators so
/// that overloads and specializations can be written per operation, and new operations can add their own tag.

#pragma once

#include <cstddef>

namespace kamping::v2::comm_op {

/// recv, irecv
struct recv {
    static constexpr std::size_t buffer_count = 1; ///< Number of buffer arguments.
};
/// mrecv, imrecv
struct mrecv {
    static constexpr std::size_t buffer_count = 1; ///< Number of buffer arguments.
};
/// bcast
struct bcast {
    static constexpr std::size_t buffer_count = 1; ///< Number of buffer arguments.
};
/// allgather
struct allgather {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// allgatherv
struct allgatherv {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// alltoall
struct alltoall {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// alltoallv
struct alltoallv {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// sendrecv, isendrecv
struct sendrecv {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// sendrecv_replace
struct sendrecv_replace {
    static constexpr std::size_t buffer_count = 1; ///< Number of buffer arguments.
};
/// reduce
struct reduce {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// allreduce
struct allreduce {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// gather
struct gather {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// gatherv
struct gatherv {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// scatter
struct scatter {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// scatterv
struct scatterv {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// scan
struct scan {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};
/// exscan
struct exscan {
    static constexpr std::size_t buffer_count = 2; ///< Number of buffer arguments.
};

} // namespace kamping::v2::comm_op
