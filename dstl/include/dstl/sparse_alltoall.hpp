// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

/// @file
/// @brief Sparse personalized all-to-all (dynamic sparse data exchange) with the NBX, PCX and RSX protocols of
/// Hoefler, Siebert and Lumsdaine, "Scalable Communication Protocols for Dynamic Sparse Data Exchange" (PPoPP 2010).

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include <mpi.h>

#include "kamping/v2/buffer.hpp"
#include "kamping/v2/cache.hpp"
#include "kamping/v2/collectives/ibarrier.hpp"
#include "kamping/v2/comm.hpp"
#include "kamping/v2/completion.hpp"
#include "kamping/v2/error.hpp"
#include "kamping/v2/handle.hpp"
#include "kamping/v2/infer.hpp"
#include "kamping/v2/info.hpp"
#include "kamping/v2/kassert.hpp"
#include "kamping/v2/p2p/isend.hpp"
#include "kamping/v2/p2p/probe.hpp"
#include "kamping/v2/p2p/send_mode.hpp"
#include "kamping/v2/request.hpp"
#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/payload.hpp"
#include "kamping/v2/views/with_type_view.hpp"
#include "kamping/v2/win.hpp"
#include "mpi/cache.hpp"
#include "mpi/error.hpp"
#include "mpi/handle.hpp"
#include "mpi/info.hpp"
#include "mpi/mpi_span.hpp"
#include "mpi/p2p/imrecv.hpp"
#include "mpi/p2p/mrecv.hpp"
#include "mpi/win.hpp"

namespace dstl {

/// @brief Tags selecting the protocol of @ref sparse_alltoall.
namespace sparse_alltoall_algorithm {
/// Nonblocking consensus: synchronous sends, probing until a nonblocking barrier completes. No collective on the
/// message counts; the default.
struct nbx_t {};
inline constexpr nbx_t nbx{};

/// Personalized census: a reduce-scatter of per-destination message counts tells each process how many messages to
/// probe for.
struct pcx_t {};
inline constexpr pcx_t pcx{};

/// Remote summing: each sender adds to a counter window on its destinations, which then know how many messages to
/// probe for.
struct rsx_t {};
inline constexpr rsx_t rsx{};
} // namespace sparse_alltoall_algorithm

/// @brief One of the tags in `sparse_alltoall_algorithm`.
template <typename T>
concept is_sparse_alltoall_algorithm =
    std::same_as<T, sparse_alltoall_algorithm::nbx_t> || std::same_as<T, sparse_alltoall_algorithm::pcx_t>
    || std::same_as<T, sparse_alltoall_algorithm::rsx_t>;

/// @brief Input of `sparse_alltoall`, in one of two forms:
/// - **sparse**: a range of `(destination, message)` pairs (`kamping::v2::sparse_nested_send_buffer`), or
/// - **dense**: a range of messages whose index is the destination (`kamping::v2::nested_send_buffer`).
///
/// Messages are sent in place, so they must be accessible through the buffer protocol
/// (`kamping::v2::buffer_message`: a pointer and a count). Contiguous ranges qualify, as do custom buffers adapted via
/// `buffer_traits` or `mpi_ptr()` / `mpi_count()`. Messages need no datatype of their own: all messages share the
/// payload datatype of `sbuf` (see `views::with_value_type`).
template <typename SBuf>
concept sparse_alltoall_send_buffer =
    (kamping::v2::nested_send_buffer<SBuf> || kamping::v2::sparse_nested_send_buffer<SBuf>)
    && kamping::v2::buffer_message<kamping::v2::nested_message_t<SBuf>>;

/// @brief Whether the messages of `SBuf` stay valid while they are being sent.
///
/// Messages are sent nonblocking while the input is iterated, so their data must outlive the loop iteration that
/// posts them. That holds when the input yields references into storage that outlives the call (e.g. a
/// `std::vector` of pairs), or when the messages do not own their data (e.g. `std::span`). It fails for messages
/// that are produced by value and own their data, e.g. `std::views::transform` returning `std::vector`s: each one
/// is destroyed at the end of its iteration while its send may still be in flight.
template <typename SBuf>
concept messages_outlive_iteration =
    std::is_lvalue_reference_v<std::ranges::range_reference_t<std::remove_reference_t<SBuf> const>>
    || std::is_lvalue_reference_v<kamping::v2::nested_message_t<SBuf>>
    || kamping::v2::borrowed_buffer<kamping::v2::nested_message_t<SBuf>>;

namespace detail {

/// Counter window of the RSX protocol: one `int64` per process, counting the messages addressed to it.
///
/// The counter only ever grows, so each exchange counts the difference to the previous one. Without local stores
/// after construction, every exchange can assert `win_assert::nostore` on both of its fences, and a window can be
/// reused across exchanges (see @ref rsx_window_cache).
class rsx_counter {
public:
    /// Collective: allocates the window on `comm`.
    explicit rsx_counter(MPI_Comm comm) {
        // Optimization hints; implementations may ignore any of them.
        kamping::v2::info info;
        info.set("no_locks", true);              // only fences, no passive-target locks
        info.set("accumulate_ordering", "none"); // the increments commute, no ordering needed
        info.set("accumulate_ops", "same_op");   // every accumulate is an MPI_SUM
        info.set("same_size", true);             // every process exposes a single counter
        info.set("same_disp_unit", true);        // with the same displacement unit
        auto [w, local] = kamping::v2::win_allocate<std::int64_t>(1, comm, info);
        _win            = std::move(w);
        _count          = local.data();
        *_count         = 0;
        // Makes the initial store visible; opens no epoch, so the first exchange can assert win_assert::noprecede.
        _win.fence(kamping::v2::win_assert::noprecede | kamping::v2::win_assert::nosucceed);
    }

    /// Collective: opens the counting epoch.
    void start() {
        _win.fence(kamping::v2::win_assert::noprecede | kamping::v2::win_assert::nostore);
    }

    /// Counts one message to `dest` (within the epoch).
    void add_message(int dest) {
        // Static, since MPI may read the origin buffer until the epoch is closed.
        static constexpr std::int64_t one = 1;
        int err = MPI_Accumulate(&one, 1, MPI_INT64_T, dest, 0, 1, MPI_INT64_T, MPI_SUM, kamping::v2::handle(_win));
        if (err != MPI_SUCCESS) {
            throw kamping::v2::mpi_error(err);
        }
    }

    /// Collective: closes the epoch and returns the number of messages addressed to this process since @ref start.
    [[nodiscard]] std::int64_t finish() {
        _win.fence(kamping::v2::win_assert::nosucceed | kamping::v2::win_assert::nostore);
        std::int64_t const total = *_count;
        std::int64_t const n     = total - _last;
        _last                    = total;
        return n;
    }

private:
    kamping::v2::win _win;
    std::int64_t*    _count = nullptr;
    std::int64_t     _last  = 0;
};

/// Posts a nonblocking send of every non-empty message in `sbuf` with `mode`, collecting the requests in `requests`.
/// `on_send(dest)` is called once per posted message, before its send. All messages use the value type of `sbuf`.
template <sparse_alltoall_send_buffer SBuf, kamping::v2::is_send_mode SendMode, typename Comm, typename OnSend>
void post_sends(
    SBuf const& sbuf, SendMode mode, int tag, Comm const& comm, kamping::v2::request_vector& requests, OnSend&& on_send
) {
    static_assert(
        messages_outlive_iteration<SBuf>,
        "sparse_alltoall: the input produces messages by value that own their data, which would be destroyed while "
        "they are being sent. Materialize the messages first (e.g. std::ranges::to<std::vector>()), or produce "
        "non-owning messages (e.g. std::span)."
    );
    MPI_Datatype const type = kamping::v2::value_type(sbuf);
    auto               send = [&](int dest, auto const& message) {
        if (kamping::v2::count(message) == 0) {
            return;
        }
        on_send(dest);
        kamping::v2::isend(
            mode,
            requests.emplace_back(),
            kamping::v2::ref_view(message) | kamping::v2::views::with_type(type),
            dest,
            tag,
            comm
        );
    };
    if constexpr (kamping::v2::sparse_nested_send_buffer<SBuf>) {
        for (auto const& [dest, message]: sbuf) {
            send(kamping::v2::to_rank(dest), message);
        }
    } else {
        int dest = 0;
        for (auto const& message: sbuf) {
            send(dest++, message);
        }
    }
}

/// PCX and RSX: receive exactly `num_recvs` messages, then wait for this process's own sends.
template <typename OnMessage, typename Comm>
void receive_counted(
    std::int64_t num_recvs, OnMessage& on_message, int tag, Comm const& comm, kamping::v2::request_vector& sends
) {
    for (std::int64_t i = 0; i < num_recvs; ++i) {
        std::invoke(on_message, kamping::v2::mprobe(kamping::v2::any_source, tag, comm));
    }
    kamping::v2::waitall(sends);
}

} // namespace detail

/// @brief Reusable RSX counter windows, one per communicator.
///
/// Pass one to the RSX overload of `sparse_alltoall` to allocate the counter window only on the first exchange on
/// each communicator, instead of on every exchange. Destroying the cache frees the windows (collective).
using rsx_window_cache = kamping::v2::cache<kamping::v2::attribute::comm, detail::rsx_counter>;

/// @brief Sparse personalized all-to-all with the NBX protocol.
///
/// Sends every non-empty message in `sbuf` and calls `on_message` with a `probe_result` for every message received.
/// Only processes that exchange messages communicate point-to-point; completion is detected with a nonblocking
/// barrier, so there is no collective on the message counts.
///
/// **Input** (see `sparse_alltoall_send_buffer`). `sbuf` is either a range of `(destination, message)` pairs, in
/// which a destination may appear more than once, or a range of messages indexed by destination (at most one entry
/// per process). Each message is a buffer (e.g. a contiguous range), sent in place; empty messages are not sent, so
/// only processes that exchange data communicate. The MPI datatype of the elements is the payload datatype of `sbuf`:
/// attach it with `views::with_value_type(dt)` or `views::with_value_pool(pool)`, or rely on the builtin datatype of
/// the element type. The dense form
/// takes O(p) local time to scan; the sparse form only touches the messages actually sent.
///
/// **Callback.** `on_message` must start receiving the message (`kamping::v2::mrecv` / `imrecv`) before it returns,
/// and must not block on anything outside MPI that depends on other processes. Messages from the same source arrive
/// in the order they were sent.
///
/// **Tags.** All messages are sent and probed with `tag` on `comm`. Consecutive calls on the same communicator must
/// use different tags, or be separated by a synchronization; and no other messages may use `tag` on `comm` during the
/// call.
///
/// @throws mpi_error if an MPI call fails.
template <
    sparse_alltoall_send_buffer                      SBuf,
    std::invocable<kamping::v2::probe_result>        OnMessage,
    kamping::v2::tag                                 Tag  = int,
    kamping::v2::convertible_to_mpi_handle<MPI_Comm> Comm = kamping::v2::comm_view>
void sparse_alltoall(
    sparse_alltoall_algorithm::nbx_t,
    SBuf&&      sbuf,
    OnMessage&& on_message,
    Tag         tag,
    Comm const& comm = kamping::v2::comm_world()
) {
    int const                   t = kamping::v2::to_tag(tag);
    kamping::v2::request_vector sends;
    // Synchronous sends: a completed send means the receiver has matched it, which is what makes it safe to enter
    // the barrier once all own sends are complete.
    detail::post_sends(sbuf, kamping::v2::send_mode::sync, t, comm, sends, [](int) {});

    kamping::v2::request barrier;
    bool                 barrier_started = false;
    while (true) {
        if (auto probe = kamping::v2::improbe(kamping::v2::any_source, t, comm)) {
            std::invoke(on_message, std::move(*probe));
        }
        if (barrier_started) {
            if (barrier.test()) {
                return;
            }
        } else if (kamping::v2::testall(sends)) {
            barrier         = kamping::v2::ibarrier(comm);
            barrier_started = true;
        }
    }
}

/// @brief Sparse personalized all-to-all with the PCX protocol.
///
/// Like the NBX overload, but each process learns the number of messages addressed to it from a reduce-scatter of
/// per-destination message counts (O(p) memory and communication per process), then probes for exactly that many.
///
/// @throws mpi_error if an MPI call fails.
template <
    sparse_alltoall_send_buffer                      SBuf,
    std::invocable<kamping::v2::probe_result>        OnMessage,
    kamping::v2::tag                                 Tag  = int,
    kamping::v2::convertible_to_mpi_handle<MPI_Comm> Comm = kamping::v2::comm_view>
void sparse_alltoall(
    sparse_alltoall_algorithm::pcx_t,
    SBuf&&      sbuf,
    OnMessage&& on_message,
    Tag         tag,
    Comm const& comm = kamping::v2::comm_world()
) {
    int const                   t = kamping::v2::to_tag(tag);
    MPI_Comm const              c = kamping::v2::handle(comm);
    std::size_t const           p = static_cast<std::size_t>(kamping::v2::comm_view{c}.size());
    std::vector<int>            counts(p, 0);
    kamping::v2::request_vector sends;
    detail::post_sends(sbuf, kamping::v2::send_mode::standard, t, comm, sends, [&](int dest) {
        KAMPING_V2_ASSERT(dest >= 0 && static_cast<std::size_t>(dest) < p, "destination rank out of range");
        ++counts[static_cast<std::size_t>(dest)];
    });

    int num_recvs = 0;
    int err       = MPI_Reduce_scatter_block(counts.data(), &num_recvs, 1, MPI_INT, MPI_SUM, c);
    if (err != MPI_SUCCESS) {
        throw kamping::v2::mpi_error(err);
    }
    detail::receive_counted(num_recvs, on_message, t, comm, sends);
}

/// @brief Sparse personalized all-to-all with the RSX protocol, using cached counter windows.
///
/// Like the NBX overload, but each sender adds to a counter window on each of its destinations, which then probe for
/// exactly as many messages as were counted. The counter window for `comm` is taken from `windows`, and allocated
/// there on the first exchange on `comm`.
///
/// @throws mpi_error if an MPI call fails.
template <
    sparse_alltoall_send_buffer                      SBuf,
    std::invocable<kamping::v2::probe_result>        OnMessage,
    kamping::v2::tag                                 Tag  = int,
    kamping::v2::convertible_to_mpi_handle<MPI_Comm> Comm = kamping::v2::comm_view>
void sparse_alltoall(
    sparse_alltoall_algorithm::rsx_t,
    SBuf&&            sbuf,
    OnMessage&&       on_message,
    Tag               tag,
    Comm const&       comm,
    rsx_window_cache& windows
) {
    int const      t       = kamping::v2::to_tag(tag);
    MPI_Comm const c       = kamping::v2::handle(comm);
    auto&          counter = windows.get_or_create(c, [c] { return detail::rsx_counter(c); });

    kamping::v2::request_vector sends;
    counter.start();
    detail::post_sends(sbuf, kamping::v2::send_mode::standard, t, comm, sends, [&](int dest) {
        counter.add_message(dest);
    });
    detail::receive_counted(counter.finish(), on_message, t, comm, sends);
}

/// @brief Sparse personalized all-to-all with the RSX protocol.
///
/// Like the cached RSX overload, but allocates and frees a counter window on every call (both collective). Prefer
/// the cached overload for repeated exchanges on the same communicator.
///
/// @throws mpi_error if an MPI call fails.
template <
    sparse_alltoall_send_buffer                      SBuf,
    std::invocable<kamping::v2::probe_result>        OnMessage,
    kamping::v2::tag                                 Tag  = int,
    kamping::v2::convertible_to_mpi_handle<MPI_Comm> Comm = kamping::v2::comm_view>
void sparse_alltoall(
    sparse_alltoall_algorithm::rsx_t,
    SBuf&&      sbuf,
    OnMessage&& on_message,
    Tag         tag,
    Comm const& comm = kamping::v2::comm_world()
) {
    rsx_window_cache windows;
    sparse_alltoall(
        sparse_alltoall_algorithm::rsx,
        std::forward<SBuf>(sbuf),
        std::forward<OnMessage>(on_message),
        std::move(tag),
        comm,
        windows
    );
}

/// @brief Sparse personalized all-to-all with the default protocol (NBX); see the NBX overload.
template <
    sparse_alltoall_send_buffer                      SBuf,
    std::invocable<kamping::v2::probe_result>        OnMessage,
    kamping::v2::tag                                 Tag  = int,
    kamping::v2::convertible_to_mpi_handle<MPI_Comm> Comm = kamping::v2::comm_view>
void sparse_alltoall(SBuf&& sbuf, OnMessage&& on_message, Tag tag, Comm const& comm = kamping::v2::comm_world()) {
    sparse_alltoall(
        sparse_alltoall_algorithm::nbx,
        std::forward<SBuf>(sbuf),
        std::forward<OnMessage>(on_message),
        std::move(tag),
        comm
    );
}

// ── Layer 2: receive into one buffer ─────────────────────────────────────────

/// @brief A recv buffer for the recv-buffer overloads of `sparse_alltoall`: any `recv_buffer`, presized or deferred
/// (e.g. `views::resize`), that cannot be mistaken for a callback.
template <typename RBuf>
concept sparse_alltoall_recv_buffer =
    kamping::v2::recv_buffer<RBuf> && !std::invocable<RBuf, kamping::v2::probe_result>;

/// @brief Sparse personalized all-to-all receiving all messages into `rbuf`, one after the other in arrival order.
///
/// Like the callback overloads (with any protocol), but each message is received at the next free position of
/// `rbuf`, in the datatype of `rbuf`. `args` are the arguments that follow the callback in the callback overloads:
/// the tag, optionally the communicator and, for RSX, optionally the cached counter windows. A flat variadic buffer
/// becomes an input via `views::chunked`:
/// @code
/// auto received = dstl::sparse_alltoall(
///     nbx, data | views::with_counts(counts) | views::auto_displs() | views::chunked, out | views::resize, tag, comm);
/// @endcode
///
/// - **Presized `rbuf`:** must have room for all received elements (asserted). Each message is received with `imrecv`
///   as soon as it is matched, so receives overlap; all are waited for before returning. Elements after the received
///   ones are left untouched.
/// - **`views::resize`:** each message is received with a blocking `mrecv` after growing `rbuf` to fit it (growing
///   keeps the elements already received, see `resize_for_receive`), so no receive is in flight when the buffer
///   moves. Finally `rbuf` is sized to exactly the received elements.
///
/// The order is the arrival order; messages from the same source keep their send order. To know which data came from
/// where, use the callback overloads.
///
/// @return The number of elements received.
/// @throws mpi_error if an MPI call fails.
template <
    is_sparse_alltoall_algorithm Algorithm,
    sparse_alltoall_send_buffer  SBuf,
    sparse_alltoall_recv_buffer  RBuf,
    typename... Args>
std::size_t sparse_alltoall(Algorithm algorithm, SBuf&& sbuf, RBuf&& rbuf, Args&&... args) {
    constexpr bool     deferred = kamping::v2::deferred_recv_buf<RBuf>;
    MPI_Datatype const type     = kamping::v2::type(rbuf);
    MPI_Aint           lb       = 0;
    MPI_Aint           extent   = 0;
    int                err      = MPI_Type_get_extent(type, &lb, &extent);
    if (err != MPI_SUCCESS) {
        throw kamping::v2::mpi_error(err);
    }

    std::size_t                 offset = 0;
    kamping::v2::request_vector pending; // presized only
    auto                        receive = [&](kamping::v2::probe_result probe) {
        auto const n = static_cast<std::size_t>(kamping::v2::detail::checked_recv_count(probe.count(type)));
        if constexpr (deferred) {
            rbuf.set_recv_count(static_cast<std::ptrdiff_t>(offset + n));
        } else {
            KAMPING_V2_ASSERT(
                offset + n <= static_cast<std::size_t>(kamping::v2::count(rbuf)),
                "sparse_alltoall: the recv buffer is too small for the received messages; pass views::resize to grow it"
            );
        }
        auto* const           base = static_cast<std::byte*>(static_cast<void*>(kamping::v2::ptr(rbuf)));
        kamping::v2::mpi_span slot(
            base + static_cast<std::ptrdiff_t>(offset) * extent,
            static_cast<std::ptrdiff_t>(n),
            type
        );
        if constexpr (deferred) {
            mpi::experimental::mrecv(slot, probe);
        } else {
            mpi::experimental::imrecv(slot, probe, pending.emplace_back());
        }
        offset += n;
    };
    sparse_alltoall(algorithm, std::forward<SBuf>(sbuf), receive, std::forward<Args>(args)...);

    if constexpr (deferred) {
        rbuf.set_recv_count(static_cast<std::ptrdiff_t>(offset));
        kamping::v2::materialize(rbuf);
    } else {
        kamping::v2::waitall(pending);
    }
    return offset;
}

/// @brief The recv-buffer overload with the default protocol (NBX).
template <sparse_alltoall_send_buffer SBuf, sparse_alltoall_recv_buffer RBuf, typename... Args>
std::size_t sparse_alltoall(SBuf&& sbuf, RBuf&& rbuf, Args&&... args) {
    return sparse_alltoall(
        sparse_alltoall_algorithm::nbx,
        std::forward<SBuf>(sbuf),
        std::forward<RBuf>(rbuf),
        std::forward<Args>(args)...
    );
}

} // namespace dstl
