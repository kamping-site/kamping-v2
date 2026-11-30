// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

#include <mpi.h>

#include "kamping/v2/cache.hpp"
#include "kamping/v2/comm_op.hpp"
#include "kamping/v2/error.hpp"
#include "kamping/v2/handle.hpp"
#include "kamping/v2/info.hpp"
#include "kamping/v2/kassert.hpp"
#include "kamping/v2/win.hpp"
#include "mpi/buffer.hpp"
#include "mpi/collectives/barrier.hpp"
#include "mpi/comm.hpp"

/// @file
/// One-sided count exchange for alltoallv: each rank writes its non-zero send counts directly into the receive counts
/// of its destinations, so a rank sends one RMA message per non-zero count instead of taking part in an `MPI_Alltoall`
/// of p counts. Use it with `views::with_count_exchange(count_exchange::rma(windows))`.

namespace kamping::v2::count_exchange {

/// Tags selecting the RMA synchronization of `count_exchange::rma`.
namespace rma_sync {
/// Active target: `MPI_Win_fence` before and after the puts.
struct fence_t {};
/// Passive target: the window stays in a `MPI_Win_lock_all` epoch; each exchange puts, flushes and ends with one
/// `MPI_Barrier`. Two slot arrays are used alternately, so no barrier is needed before the puts.
struct lock_all_t {};
inline constexpr fence_t    fence{};    ///< See @ref fence_t.
inline constexpr lock_all_t lock_all{}; ///< See @ref lock_all_t.
} // namespace rma_sync

/// One of the `rma_sync` tags.
template <typename T>
concept rma_sync_tag = std::same_as<T, rma_sync::fence_t> || std::same_as<T, rma_sync::lock_all_t>;

/// @brief The window of `count_exchange::rma` on one communicator: one receive-count slot per sender (two with
/// `rma_sync::lock_all`).
///
/// Allocating and freeing it is collective. Cache it across exchanges with @ref rma_cache.
template <rma_sync_tag Sync = rma_sync::fence_t>
class rma_window {
public:
    /// Collective: allocates the window on `comm`.
    explicit rma_window(MPI_Comm comm) {
        mpi::experimental::comm_view cv{comm};
        _rank = cv.rank();
        _size = static_cast<std::size_t>(cv.size());

        // Optimization hints; implementations may ignore any of them.
        kamping::v2::info info;
        info.set("same_size", true);
        info.set("same_disp_unit", true);
        if constexpr (std::is_same_v<Sync, rma_sync::fence_t>) {
            info.set("no_locks", true);
        }
        auto [w, local] = kamping::v2::win_allocate<int>(num_buffers * _size, comm, info);
        _win            = std::move(w);
        _slots          = local;
        std::ranges::fill(_slots, 0);

        if constexpr (std::is_same_v<Sync, rma_sync::lock_all_t>) {
            int err = MPI_Win_lock_all(MPI_MODE_NOCHECK, kamping::v2::handle(_win));
            if (err != MPI_SUCCESS) {
                throw kamping::v2::mpi_error(err);
            }
            err = MPI_Win_sync(kamping::v2::handle(_win));
            if (err != MPI_SUCCESS) {
                throw kamping::v2::mpi_error(err);
            }
            // No process may put before all have zeroed their slots.
            mpi::experimental::barrier(comm);
        }
    }

    rma_window(rma_window const&)            = delete;
    rma_window& operator=(rma_window const&) = delete;
    rma_window(rma_window&&)                 = delete;
    rma_window& operator=(rma_window&&)      = delete;

    /// Collective: ends the passive-target epoch (`rma_sync::lock_all`) and frees the window.
    ~rma_window() {
        if constexpr (std::is_same_v<Sync, rma_sync::lock_all_t>) {
            // Errors cannot be reported from a destructor; the window is freed regardless.
            MPI_Win_unlock_all(kamping::v2::handle(_win));
        }
    }

    /// Collective: writes `send_counts[i]` into slot `rank` of process `i` (for non-zero counts) and returns the
    /// counts written into this process's slots in `recv_counts`.
    void exchange(std::span<int const> send_counts, std::span<int> recv_counts, MPI_Comm comm) {
        KAMPING_V2_ASSERT(
            send_counts.size() == _size && recv_counts.size() == _size,
            "send and receive counts must have one entry per process"
        );
        // The puts read directly from send_counts: an origin buffer must stay unchanged until its put completes, which
        // happens at the closing fence or MPI_Win_flush_all, both inside this call.
        if constexpr (std::is_same_v<Sync, rma_sync::fence_t>) {
            std::ranges::fill(_slots, 0);
            _win.fence(kamping::v2::win_assert::noprecede);
            put_nonzero(send_counts, 0);
            _win.fence(kamping::v2::win_assert::nostore | kamping::v2::win_assert::nosucceed);
            std::ranges::copy(_slots, recv_counts.begin());
        } else {
            std::size_t const offset = _next * _size;
            put_nonzero(send_counts, offset);
            int err = MPI_Win_flush_all(kamping::v2::handle(_win));
            if (err != MPI_SUCCESS) {
                throw kamping::v2::mpi_error(err);
            }
            mpi::experimental::barrier(comm);
            err = MPI_Win_sync(kamping::v2::handle(_win));
            if (err != MPI_SUCCESS) {
                throw kamping::v2::mpi_error(err);
            }
            auto current = _slots.subspan(offset, _size);
            std::ranges::copy(current, recv_counts.begin());
            // Reused two exchanges later, after the next exchange's barrier, which this process enters only after
            // these stores are synchronized.
            std::ranges::fill(current, 0);
            err = MPI_Win_sync(kamping::v2::handle(_win));
            if (err != MPI_SUCCESS) {
                throw kamping::v2::mpi_error(err);
            }
            _next = 1 - _next;
        }
    }

private:
    static constexpr std::size_t num_buffers = std::is_same_v<Sync, rma_sync::lock_all_t> ? 2 : 1;

    void put_nonzero(std::span<int const> send_counts, std::size_t offset) {
        for (std::size_t dest = 0; dest < _size; ++dest) {
            if (send_counts[dest] == 0) {
                continue;
            }
            int err = MPI_Put(
                &send_counts[dest],
                1,
                MPI_INT,
                static_cast<int>(dest),
                static_cast<MPI_Aint>(offset) + _rank,
                1,
                MPI_INT,
                kamping::v2::handle(_win)
            );
            if (err != MPI_SUCCESS) {
                throw kamping::v2::mpi_error(err);
            }
        }
    }

    kamping::v2::win _win;
    std::span<int>   _slots;
    std::size_t      _size = 0;
    int              _rank = 0;
    std::size_t      _next = 0;
};

/// @brief Windows of `count_exchange::rma`, one per communicator, allocated on the first exchange on it.
///
/// Destroying the cache frees the windows, which is collective (see `kamping::v2::cache`).
template <rma_sync_tag Sync = rma_sync::fence_t>
class rma_cache : public kamping::v2::cache<kamping::v2::attribute::comm, rma_window<Sync>> {};

/// @brief One-sided count exchange for `alltoallv`: each rank puts its non-zero send counts into a window holding
/// the receive counts of each destination.
///
/// The exchange costs one `MPI_Put` per non-zero count plus the synchronization chosen by `Sync`, instead of an
/// `MPI_Alltoall` of p counts per rank. With a @ref rma_cache, the window is allocated on the first exchange on a
/// communicator and reused; without one, each exchange allocates and frees a window (both collective).
///
/// @code
/// count_exchange::rma_cache windows;
/// v2::alltoallv(send, recv | views::auto_counts | views::with_count_exchange(count_exchange::rma(windows))
///                     | views::auto_displs | views::resize_v, comm);
/// @endcode
template <rma_sync_tag Sync = rma_sync::fence_t>
class rma {
public:
    /// Allocates and frees a window on every exchange.
    rma() = default;

    /// Allocates and frees a window on every exchange, synchronized with `Sync`.
    explicit rma(Sync) {}

    /// Takes the window for each communicator from `windows`. `windows` must outlive the exchanges.
    explicit rma(rma_cache<Sync>& windows) : _windows(&windows) {}

    /// Exchanges the send counts of `sbuf` into `recv_counts`.
    template <mpi::experimental::send_buffer_v SBuf>
    void operator()(comm_op::alltoallv, SBuf const& sbuf, std::span<int> recv_counts, MPI_Comm comm) const {
        auto const&          counts = mpi::experimental::counts(sbuf);
        std::span<int const> send_counts{std::ranges::data(counts), std::ranges::size(counts)};
        if (_windows != nullptr) {
            _windows->get_or_create(
                        comm,
                        [comm] { return rma_window<Sync>(comm); }
            ).exchange(send_counts, recv_counts, comm);
        } else {
            rma_window<Sync> window(comm);
            window.exchange(send_counts, recv_counts, comm);
        }
    }

private:
    rma_cache<Sync>* _windows = nullptr;
};

template <rma_sync_tag Sync>
rma(Sync) -> rma<Sync>;

template <rma_sync_tag Sync>
rma(rma_cache<Sync>&) -> rma<Sync>;

} // namespace kamping::v2::count_exchange
