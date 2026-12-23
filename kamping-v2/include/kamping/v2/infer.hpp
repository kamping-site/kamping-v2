// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <cstddef>
#include <cstdio>
#include <exception>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include <mpi.h>

#include "kamping/v2/comm_op.hpp"
#include "kamping/v2/count_exchange.hpp"
#include "kamping/v2/instrumentation.hpp"
#include "kamping/v2/p2p/probe.hpp"
#include "kamping/v2/status.hpp"
#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/ref_single_view.hpp"
#include "mpi/collectives/allgather.hpp"
#include "mpi/collectives/alltoall.hpp"
#include "mpi/collectives/bcast.hpp"
#include "mpi/collectives/gather.hpp"
#include "mpi/collectives/scatter.hpp"
#include "mpi/comm.hpp"
#include "mpi/p2p/probe.hpp"
#include "mpi/p2p/sendrecv.hpp"
#include "mpi/sentinels.hpp"

/// @file
/// infer() transfers metadata from the sending to the receiving side before an MPI operation is issued. Every
/// `kamping::v2` wrapper calls `kamping::v2::infer(comm_op::<operation>{}, buffers..., arguments...)` first.
///
/// infer() selects `infer_traits<Op, Bufs...>` by the operation tag and the types of the operation's buffers, with one
/// overload per operation. The
/// primary template calls default_infer(), whose overloads below size deferred receive buffers (see deferred_recv_buf /
/// deferred_recv_buf_v) and are no-ops for all other buffers. Specialize `infer_traits` to transfer your own metadata
/// for any buffer types, including types you do not own, combinations of send and receive buffers, or families of
/// buffers (with a constrained partial specialization); call default_infer() from it to keep the default behavior.

namespace kamping::v2 {

namespace detail {
/// Returns the probed element count, or terminates if the message is not a whole number of elements of the receive
/// buffer's datatype (MPI_Get_count yields MPI_UNDEFINED).
///
/// Checked in all build types, since the count depends on what the remote rank sent. Terminates rather than throws
/// because a message matched by MPI_Mprobe cannot be dropped (see mpi::experimental::message) and a mismatch between
/// the sent and received datatype is a programming error.
inline std::ptrdiff_t checked_recv_count(std::optional<int> count) noexcept {
    if (!count) {
        std::fprintf(
            stderr,
            "kamping: probed message is not a whole number of elements of the receive buffer's datatype "
            "(MPI_Get_count returned MPI_UNDEFINED). Check that sender and receiver use matching datatypes.\n"
        );
        std::fflush(stderr);
        std::terminate();
    }
    return static_cast<std::ptrdiff_t>(*count);
}

/// Sizes a deferred receive buffer from the status of a probed message (a `status` or a `probe_result`).
template <mpi::experimental::recv_buffer RBuf>
void size_from_probe(RBuf& rbuf, v2::const_status_view status) {
    rbuf.set_recv_count(checked_recv_count(status.count(mpi::experimental::type(rbuf))));
}

/// Sizes a deferred receive buffer to `factor * count(sbuf)`, for operations whose receive count follows from the send
/// count by MPI's matching rules. A no-op for other receive buffers.
///
/// With `inplace`, the receive buffer already holds this rank's data and its size, so it cannot be deferred.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void size_from_send_count(SBuf const& sbuf, RBuf& rbuf, std::ptrdiff_t factor) {
    static_assert(
        !(kamping::v2::deferred_recv_buf<RBuf>
          && std::is_same_v<std::remove_cvref_t<SBuf>, mpi::experimental::inplace_t>),
        "with inplace, the receive buffer holds the data and determines the count, so it cannot be a deferred receive "
        "buffer (e.g. views::resize); pass the container directly"
    );
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        rbuf.set_recv_count(factor * static_cast<std::ptrdiff_t>(mpi::experimental::count(sbuf)));
    }
}

/// Fills the deferred counts of a variadic receive buffer: sizes them for `comm_size` ranks, lets `fill` write them
/// (e.g. with a collective), then commits them so that views stacked on top can update derived state.
template <typename RBuf, typename Fill>
void receive_counts(RBuf& rbuf, int comm_size, Fill&& fill) {
    rbuf.set_comm_size(comm_size);
    std::forward<Fill>(fill)(mpi::experimental::counts(rbuf));
    rbuf.commit_counts();
}

/// Rejects a count exchange chosen by the send buffer of a variadic operation (alltoallv, allgatherv, scatterv): only
/// the receive buffer of alltoallv and allgatherv chooses, so it would be ignored.
template <typename SBuf>
constexpr void check_send_side_count_exchange() {
    static_assert(
        !kamping::v2::chooses_count_exchange<SBuf>,
        "the send buffer chooses a count exchange, which would be ignored: only the receive buffer of alltoallv and "
        "allgatherv chooses one (views::with_count_exchange)"
    );
}

/// Rejects a count exchange chosen by the receive buffer of an operation that does not use count exchange strategies
/// (gatherv: only root sizes its counts, so they are always gathered to root).
template <typename RBuf>
constexpr void check_no_count_exchange() {
    static_assert(
        !kamping::v2::chooses_count_exchange<RBuf>,
        "this operation does not use count exchange strategies (gatherv always gathers the counts to root); remove "
        "views::with_count_exchange from the receive buffer"
    );
}

/// Fills the deferred counts of `rbuf` with the count exchange it chooses (see count_exchange_of()).
template <typename Op, typename SBuf, typename RBuf>
void exchange_counts(Op op, SBuf const& sbuf, RBuf& rbuf, int comm_size, MPI_Comm comm) {
    auto&& exchange = kamping::v2::count_exchange_of(rbuf);
    static_assert(
        kamping::v2::count_exchange_for<std::remove_reference_t<decltype(exchange)>, Op, SBuf>,
        "the count exchange chosen by the receive buffer (views::with_count_exchange) does not support this operation"
    );
    receive_counts(rbuf, comm_size, [&](std::span<int> recv_counts) {
        KAMPING_V2_REGION("kamping.count_exchange");
        exchange(op, sbuf, recv_counts, comm);
    });
}
} // namespace detail

// ---- Default infer() overloads ----------------------------------------------

/// recv / irecv: probes the message (`MPI_Mprobe`, or `MPI_Probe` if the buffer does not support matched probes) to
/// size a deferred receive buffer. Returns the matched `MPI_Message`, or the resolved `{source, tag}` after a plain
/// probe, which the caller then receives.
template <mpi::experimental::recv_buffer RBuf>
auto default_infer(comm_op::recv, RBuf& rbuf, int source, int tag, MPI_Comm comm) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        KAMPING_V2_REGION("kamping.probe");
        if constexpr (!kamping::v2::supports_matched_probe<RBuf>) {
            // Matched recv is disabled for this buffer type (e.g. GPU buffers with
            // MPI implementations that don't support GPU-aware MPI_Mrecv).
            // Use a plain MPI_Probe and return the resolved {source, tag} so recv.hpp
            // can issue a targeted MPI_Recv rather than a wildcard one.
            v2::status status;
            mpi::experimental::probe(source, tag, comm, status);
            v2::detail::size_from_probe(rbuf, status);
            return std::pair{status.source(), status.tag()};
        } else {
            auto res = v2::mprobe(source, tag, comm);
            v2::detail::size_from_probe(rbuf, res);
            return res.release();
        }
    }
}

/// mrecv / imrecv: the message has already been probed, so a deferred receive buffer is sized from the probed count.
template <mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::mrecv, RBuf& rbuf, v2::probe_result const& probe) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        v2::detail::size_from_probe(rbuf, probe);
    }
}

/// bcast: broadcasts root's count to size a deferred buffer on the other ranks.
template <mpi::experimental::send_recv_buffer SRBuf>
auto default_infer(comm_op::bcast, SRBuf& srbuf, int root, MPI_Comm comm) {
    if constexpr (kamping::v2::deferred_recv_buf<SRBuf>) {
        mpi::experimental::comm_view cv{comm};
        int send_count = cv.rank() == root ? static_cast<int>(mpi::experimental::count(srbuf)) : 0;
        mpi::experimental::bcast(v2::views::ref_single(send_count), root, comm);
        if (cv.rank() != root) {
            srbuf.set_recv_count(static_cast<std::ptrdiff_t>(send_count));
        }
    }
}

/// allgather: sizes a deferred receive buffer to `comm_size * count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::allgather, SBuf const& sbuf, RBuf& rbuf, MPI_Comm comm) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        v2::detail::size_from_send_count(sbuf, rbuf, mpi::experimental::comm_view{comm}.size());
    }
}

/// allgatherv: fills the deferred counts of the receive buffer with the send counts, by default with an allgather
/// (see count_exchange.hpp).
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer_v RBuf>
void default_infer(comm_op::allgatherv, SBuf const& sbuf, RBuf& rbuf, MPI_Comm comm) {
    v2::detail::check_send_side_count_exchange<SBuf>();
    if constexpr (kamping::v2::deferred_recv_buf_v<RBuf>) {
        v2::detail::exchange_counts(comm_op::allgatherv{}, sbuf, rbuf, mpi::experimental::comm_view{comm}.size(), comm);
    }
}

/// alltoall: sizes a deferred receive buffer to `count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::alltoall, SBuf const& sbuf, RBuf& rbuf, MPI_Comm /* comm */) {
    v2::detail::size_from_send_count(sbuf, rbuf, 1);
}

/// alltoallv: tells a deferred send buffer (e.g. flatten_v_view) the communicator size so it can lay out its counts,
/// then fills the deferred counts of the receive buffer with the send counts, by default with an alltoall (see
/// count_exchange.hpp). `sbuf` is non-const for the former.
template <mpi::experimental::send_buffer_v SBuf, mpi::experimental::recv_buffer_v RBuf>
void default_infer(comm_op::alltoallv, SBuf& sbuf, RBuf& rbuf, MPI_Comm comm) {
    v2::detail::check_send_side_count_exchange<SBuf>();
    if constexpr (kamping::v2::deferred_send_buf_v<SBuf> || kamping::v2::deferred_recv_buf_v<RBuf>) {
        int comm_size = mpi::experimental::comm_view{comm}.size();
        if constexpr (kamping::v2::deferred_send_buf_v<SBuf>) {
            sbuf.set_comm_size(comm_size);
        }
        if constexpr (kamping::v2::deferred_recv_buf_v<RBuf>) {
            v2::detail::exchange_counts(comm_op::alltoallv{}, std::as_const(sbuf), rbuf, comm_size, comm);
        }
    }
}

/// sendrecv / isendrecv: exchanges the send counts to size a deferred receive buffer.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(
    comm_op::sendrecv, SBuf const& sbuf, RBuf& rbuf, int dest, int send_tag, int source, int recv_tag, MPI_Comm comm
) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        int send_count = static_cast<int>(mpi::experimental::count(sbuf));
        int recv_count = 0;
        mpi::experimental::sendrecv(
            v2::views::ref_single(send_count),
            dest,
            send_tag,
            v2::views::ref_single(recv_count),
            source,
            recv_tag,
            comm,
            MPI_STATUS_IGNORE
        );
        rbuf.set_recv_count(static_cast<std::ptrdiff_t>(recv_count));
    }
}

/// sendrecv_replace: nothing to infer for a buffer of known size.
///
/// A deferred buffer is rejected: `MPI_Sendrecv_replace` uses one count for both directions, so the buffer cannot be
/// sized to the incoming message without changing what is sent. A buffer type that can handle this itself, e.g. by
/// exchanging additional metadata, can specialize `infer_traits<comm_op::sendrecv_replace, T>`.
template <mpi::experimental::send_recv_buffer SRBuf>
void default_infer(
    comm_op::sendrecv_replace,
    SRBuf&,
    int /* dest */,
    int /* send_tag */,
    int /* source */,
    int /* recv_tag */,
    MPI_Comm
) {
    static_assert(
        !kamping::v2::deferred_recv_buf<SRBuf>,
        "sendrecv_replace sends and receives count(send_recv_buf) elements and cannot resize the buffer; use sendrecv "
        "with a separate receive buffer for messages of unknown size"
    );
}

/// reduce: sizes a deferred receive buffer on root to `count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::reduce, SBuf const& sbuf, RBuf& rbuf, MPI_Op, int root, MPI_Comm comm) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        if (mpi::experimental::comm_view{comm}.rank() == root) {
            v2::detail::size_from_send_count(sbuf, rbuf, 1);
        }
    }
}

/// allreduce: sizes a deferred receive buffer to `count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::allreduce, SBuf const& sbuf, RBuf& rbuf, MPI_Op, MPI_Comm) {
    v2::detail::size_from_send_count(sbuf, rbuf, 1);
}

/// gather: sizes a deferred receive buffer on root to `comm_size * count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::gather, SBuf const& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        mpi::experimental::comm_view cv{comm};
        if (cv.rank() == root) {
            v2::detail::size_from_send_count(sbuf, rbuf, cv.size());
        }
    }
}

/// gatherv: gathers the send counts into the deferred counts of the receive buffer on root.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer_v RBuf>
void default_infer(comm_op::gatherv, SBuf const& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    v2::detail::check_no_count_exchange<RBuf>();
    if constexpr (kamping::v2::deferred_recv_buf_v<RBuf>) {
        mpi::experimental::comm_view cv{comm};
        int                          my_count = static_cast<int>(mpi::experimental::count(sbuf));
        if (cv.rank() == root) {
            rbuf.set_comm_size(cv.size());
        }
        mpi::experimental::gather(v2::views::ref_single(my_count), mpi::experimental::counts(rbuf), root, comm);
        if (cv.rank() == root) {
            rbuf.commit_counts();
        }
    }
}

/// scatter: broadcasts root's per-rank count to size a deferred receive buffer.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::scatter, SBuf const& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        mpi::experimental::comm_view cv{comm};
        int                          per_rank_count = static_cast<int>(mpi::experimental::count(sbuf)) / cv.size();
        mpi::experimental::bcast(v2::views::ref_single(per_rank_count), root, comm);
        rbuf.set_recv_count(static_cast<std::ptrdiff_t>(per_rank_count));
    }
}

/// scatterv: tells a deferred send buffer on root the communicator size, then scatters root's send counts to size a
/// deferred receive buffer. `sbuf` is non-const for the former; non-root ranks pass `null_buf_v`.
template <mpi::experimental::send_buffer_v SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::scatterv, SBuf& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    v2::detail::check_send_side_count_exchange<SBuf>();
    if constexpr (kamping::v2::deferred_send_buf_v<SBuf>) {
        mpi::experimental::comm_view cv{comm};
        if (cv.rank() == root) {
            sbuf.set_comm_size(cv.size());
        }
    }
    if constexpr (kamping::v2::deferred_recv_buf<RBuf>) {
        int recv_count = 0;
        mpi::experimental::scatter(mpi::experimental::counts(sbuf), v2::views::ref_single(recv_count), root, comm);
        rbuf.set_recv_count(static_cast<std::ptrdiff_t>(recv_count));
    }
}

/// scan: sizes a deferred receive buffer to `count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::scan, SBuf const& sbuf, RBuf& rbuf, MPI_Op, MPI_Comm) {
    v2::detail::size_from_send_count(sbuf, rbuf, 1);
}

/// exscan: sizes a deferred receive buffer to `count(sbuf)`; not with `inplace`.
template <mpi::experimental::send_buffer SBuf, mpi::experimental::recv_buffer RBuf>
void default_infer(comm_op::exscan, SBuf const& sbuf, RBuf& rbuf, MPI_Op, MPI_Comm) {
    v2::detail::size_from_send_count(sbuf, rbuf, 1);
}

// ---- Customization ---------------------------------------------------------

/// @brief How infer() transfers metadata for operation `Op` with buffers of types `Bufs...` (cv-ref removed, in the
/// order of the operation's arguments: send and receive buffer, or the single buffer of recv, mrecv, bcast and
/// sendrecv_replace).
///
/// The primary template calls `default_infer(Op{}, args...)`. Specialize it, in `kamping::v2`, with a static member
/// function `infer` taking the same arguments as the matching default_infer() overload without the tag, e.g.
///
/// @code
/// template <typename SBuf, my::checked_buffer RBuf>
/// struct kamping::v2::infer_traits<kamping::v2::comm_op::alltoallv, SBuf, RBuf> {
///     static void infer(SBuf& sbuf, RBuf& rbuf, MPI_Comm comm) {
///         my::exchange_checks(sbuf, rbuf, comm);                                           // own metadata
///         kamping::v2::default_infer(kamping::v2::comm_op::alltoallv{}, sbuf, rbuf, comm); // then the default
///     }
/// };
/// @endcode
///
/// A specialization must be visible wherever the operation is called with these buffer types, so declare it next to
/// the buffer type. It must be the same on all ranks taking part in the operation.
///
/// Overloads of infer() in your own namespace are not called: infer() is not an ADL customization point. Move such an
/// overload into a specialization of `infer_traits`.
// The primary template calls default_infer() qualified, which only finds overloads declared before it: a
// default_infer() overload for a new operation belongs into this header, above this point.
template <typename Op, typename... Bufs>
struct infer_traits {
    /// Calls the default: `default_infer(Op{}, args...)`.
    template <typename... Args>
    static decltype(auto) infer(Args&&... args) {
        return kamping::v2::default_infer(Op{}, std::forward<Args>(args)...);
    }
};

// Dispatch: one overload per operation. Its signature names the buffers; their types (cv-ref removed) select
// infer_traits.

/// @brief Transfers metadata before an operation, by calling `infer_traits<Op, Bufs...>::infer(args...)` with the
/// operation's tag and buffer types. Called by every `kamping::v2` wrapper before its MPI call, one overload per
/// operation; call it qualified when writing a wrapper of your own.
template <typename RBuf>
decltype(auto) infer(comm_op::recv, RBuf& rbuf, int source, int tag, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::recv, std::remove_cvref_t<RBuf>>::infer(rbuf, source, tag, comm);
}

/// @brief mrecv: see the overload for recv.
template <typename RBuf>
decltype(auto) infer(comm_op::mrecv, RBuf& rbuf, v2::probe_result const& probe) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::mrecv, std::remove_cvref_t<RBuf>>::infer(rbuf, probe);
}

/// @brief bcast: see the overload for recv.
template <typename SRBuf>
decltype(auto) infer(comm_op::bcast, SRBuf& srbuf, int root, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::bcast, std::remove_cvref_t<SRBuf>>::infer(srbuf, root, comm);
}

/// @brief allgather: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::allgather, SBuf& sbuf, RBuf& rbuf, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::allgather, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        comm
    );
}

/// @brief allgatherv: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::allgatherv, SBuf& sbuf, RBuf& rbuf, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::allgatherv, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        comm
    );
}

/// @brief alltoall: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::alltoall, SBuf& sbuf, RBuf& rbuf, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::alltoall, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        comm
    );
}

/// @brief alltoallv: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::alltoallv, SBuf& sbuf, RBuf& rbuf, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::alltoallv, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        comm
    );
}

/// @brief sendrecv: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto)
infer(comm_op::sendrecv, SBuf& sbuf, RBuf& rbuf, int dest, int send_tag, int source, int recv_tag, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::sendrecv, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        dest,
        send_tag,
        source,
        recv_tag,
        comm
    );
}

/// @brief sendrecv_replace: see the overload for recv.
template <typename SRBuf>
decltype(auto)
infer(comm_op::sendrecv_replace, SRBuf& srbuf, int dest, int send_tag, int source, int recv_tag, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::sendrecv_replace, std::remove_cvref_t<SRBuf>>::infer(
        srbuf,
        dest,
        send_tag,
        source,
        recv_tag,
        comm
    );
}

/// @brief reduce: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::reduce, SBuf& sbuf, RBuf& rbuf, MPI_Op op, int root, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::reduce, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        op,
        root,
        comm
    );
}

/// @brief allreduce: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::allreduce, SBuf& sbuf, RBuf& rbuf, MPI_Op op, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::allreduce, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        op,
        comm
    );
}

/// @brief gather: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::gather, SBuf& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::gather, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        root,
        comm
    );
}

/// @brief gatherv: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::gatherv, SBuf& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::gatherv, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        root,
        comm
    );
}

/// @brief scatter: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::scatter, SBuf& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::scatter, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        root,
        comm
    );
}

/// @brief scatterv: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::scatterv, SBuf& sbuf, RBuf& rbuf, int root, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::scatterv, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        root,
        comm
    );
}

/// @brief scan: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::scan, SBuf& sbuf, RBuf& rbuf, MPI_Op op, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::scan, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        op,
        comm
    );
}

/// @brief exscan: see the overload for recv.
template <typename SBuf, typename RBuf>
decltype(auto) infer(comm_op::exscan, SBuf& sbuf, RBuf& rbuf, MPI_Op op, MPI_Comm comm) {
    KAMPING_V2_REGION("kamping.infer");
    return infer_traits<comm_op::exscan, std::remove_cvref_t<SBuf>, std::remove_cvref_t<RBuf>>::infer(
        sbuf,
        rbuf,
        op,
        comm
    );
}

} // namespace kamping::v2
