// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <utility>

#include <mpi.h>

#include "kamping/v2/comm_op.hpp"
#include "kamping/v2/infer.hpp"
#include "kamping/v2/kassert.hpp"
#include "kamping/v2/layout_check.hpp"
#include "kamping/v2/result.hpp"
#include "mpi/collectives/alltoallv.hpp"
#include "mpi/handle.hpp"

namespace kamping::v2 {
/// Exchanges variable amounts of data between all ranks (`MPI_Alltoallv`).
///
/// `sbuf` is a variadic buffer, e.g. `data | views::with_counts(c) | views::auto_displs()` or `nested |
/// views::flatten_v()`. If `rbuf` has deferred counts (e.g. `auto_recv_v<T>()`), the counts are exchanged first and
/// `rbuf` is sized to fit.
/// @return The send and receive buffer (owned if passed as rvalue, borrowed otherwise).
template <
    mpi::experimental::send_buffer_v                       SBuf,
    mpi::experimental::recv_buffer_v                       RBuf,
    mpi::experimental::convertible_to_mpi_handle<MPI_Comm> Comm>
auto alltoallv(SBuf&& sbuf, RBuf&& rbuf, Comm const& comm) -> result<SBuf, RBuf> {
    result<SBuf, RBuf> res{std::forward<SBuf>(sbuf), std::forward<RBuf>(rbuf)};
    kamping::v2::infer(comm_op::alltoallv{}, res.send, res.recv, mpi::experimental::handle(comm));
    KAMPING_V2_ASSERT(
        detail::layout_fits_storage(res.send, mpi::experimental::handle(comm)),
        "the counts and displacements of the send buffer exceed its container"
    );
    KAMPING_V2_ASSERT(
        detail::layout_fits_storage(res.recv, mpi::experimental::handle(comm)),
        "the counts and displacements of the receive buffer exceed its container"
    );
    mpi::experimental::alltoallv(res.send, res.recv, comm);
    return res;
}
} // namespace kamping::v2
