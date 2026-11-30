// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

/// @file
/// Operation tags for infer() (see infer.hpp).
///
/// Each `kamping::v2::` wrapper calls `kamping::v2::infer(comm_op::<operation>{}, ...)` before issuing its MPI call.
/// The tag selects the infer() overload, `infer_traits` and the `default_infer()` overload; count exchange strategies
/// are also called with it (see count_exchange.hpp). Tags are types rather than enumerators so that overloads and
/// specializations can be written per operation, and new operations can add their own tag.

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
