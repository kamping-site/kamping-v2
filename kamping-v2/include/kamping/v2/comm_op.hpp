// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

/// @file
/// Operation tags for infer() (see infer.hpp).
///
/// Each `kamping::v2::` wrapper calls `kamping::v2::infer(comm_op::<operation>{}, ...)` before issuing its MPI call.
/// Count exchange strategies are also called with the tag (see count_exchange.hpp). Tags are types rather than
/// enumerators so that a strategy can implement the operations it supports as overloads.

#pragma once

namespace kamping::v2::comm_op {

struct recv {};             ///< recv, irecv
struct mrecv {};            ///< mrecv, imrecv
struct bcast {};            ///< bcast
struct allgather {};        ///< allgather
struct allgatherv {};       ///< allgatherv
struct alltoall {};         ///< alltoall
struct alltoallv {};        ///< alltoallv
struct sendrecv {};         ///< sendrecv, isendrecv
struct sendrecv_replace {}; ///< sendrecv_replace
struct reduce {};           ///< reduce
struct allreduce {};        ///< allreduce
struct gather {};           ///< gather
struct gatherv {};          ///< gatherv
struct scatter {};          ///< scatter
struct scatterv {};         ///< scatterv
struct scan {};             ///< scan
struct exscan {};           ///< exscan

} // namespace kamping::v2::comm_op
