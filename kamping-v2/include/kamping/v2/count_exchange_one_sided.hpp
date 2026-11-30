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
/// of its destinations, so a rank sends one `MPI_Put` per non-zero count instead of taking part in an `MPI_Alltoall`
/// of p counts. Use it with `views::with_count_exchange(count_exchange::one_sided(windows))`.

namespace kamping::v2::count_exchange {

/// Tags selecting the synchronization of `count_exchange::one_sided`.
namespace one_sided_sync {
/// Active target: `MPI_Win_fence` before and after the puts.
struct fence_t {};
/// Passive target: the window stays in a `MPI_Win_lock_all` epoch; each exchange puts, flushes and ends with one
/// `MPI_Barrier`. Two slot arrays are used alternately, so no barrier is needed before the puts.
struct lock_all_t {};
inline constexpr fence_t    fence{};    ///< See @ref fence_t.
inline constexpr lock_all_t lock_all{}; ///< See @ref lock_all_t.
} // namespace one_sided_sync

/// One of the `one_sided_sync` tags.
template <typename T>
concept one_sided_sync_tag = std::same_as<T, one_sided_sync::fence_t> || std::same_as<T, one_sided_sync::lock_all_t>;

namespace detail {

/// The window of `count_exchange::one_sided` on one communicator: one receive-count slot per sender (two with
/// `one_sided_sync::lock_all`).
///
/// Allocating and freeing it is collective. Kept per communicator by `one_sided_windows`.
template <one_sided_sync_tag Sync = one_sided_sync::fence_t>
class one_sided_window {
public:
    /// Collective: allocates the window on `comm`.
    explicit one_sided_window(MPI_Comm comm) {
        mpi::experimental::comm_view cv{comm};
        _rank = cv.rank();
        _size = static_cast<std::size_t>(cv.size());

        // Optimization hints; implementations may ignore any of them.
        kamping::v2::info info;
        info.set("same_size", true);
        info.set("same_disp_unit", true);
        if constexpr (std::is_same_v<Sync, one_sided_sync::fence_t>) {
            info.set("no_locks", true);
        }
        auto [w, local] = kamping::v2::win_allocate<int>(num_buffers * _size, comm, info);
        _win            = std::move(w);
        _slots          = local;
        std::ranges::fill(_slots, 0);

        if constexpr (std::is_same_v<Sync, one_sided_sync::lock_all_t>) {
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

    one_sided_window(one_sided_window const&)            = delete;
    one_sided_window& operator=(one_sided_window const&) = delete;
    one_sided_window(one_sided_window&&)                 = delete;
    one_sided_window& operator=(one_sided_window&&)      = delete;

    /// Collective: ends the passive-target epoch (`one_sided_sync::lock_all`) and frees the window.
    ~one_sided_window() {
        if constexpr (std::is_same_v<Sync, one_sided_sync::lock_all_t>) {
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
        if constexpr (std::is_same_v<Sync, one_sided_sync::fence_t>) {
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
    static constexpr std::size_t num_buffers = std::is_same_v<Sync, one_sided_sync::lock_all_t> ? 2 : 1;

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

} // namespace detail

/// @brief The windows of `count_exchange::one_sided`: one per communicator, allocated on the first exchange on it and
/// reused by later exchanges on the same communicator.
///
/// Freeing a communicator frees its window. Destroying the object frees the remaining ones; both are collective, and
/// it must happen before MPI is finalized (see `kamping::v2::cache`).
template <one_sided_sync_tag Sync = one_sided_sync::fence_t>
class one_sided_windows : public kamping::v2::cache<kamping::v2::attribute::comm, detail::one_sided_window<Sync>> {};

/// @brief One-sided count exchange for `alltoallv`: each rank puts its non-zero send counts into a window holding
/// the receive counts of each destination.
///
/// The exchange costs one `MPI_Put` per non-zero count plus the synchronization chosen by `Sync`, instead of an
/// `MPI_Alltoall` of p counts per rank. The windows come from a @ref one_sided_windows, which allocates the window of a
/// communicator on the first exchange on it and reuses it afterwards. There is deliberately no form without it:
/// allocating and freeing a window on every exchange (both collective) would cost more than the exchange saves.
///
/// @code
/// count_exchange::one_sided_windows windows;
/// v2::alltoallv(send, recv | views::auto_counts | views::with_count_exchange(count_exchange::one_sided(windows))
///                     | views::auto_displs | views::resize_v, comm);
/// @endcode
template <one_sided_sync_tag Sync = one_sided_sync::fence_t>
class one_sided {
public:
    /// Takes the window for each communicator from `windows`, which must outlive the exchanges.
    explicit one_sided(one_sided_windows<Sync>& windows) noexcept : _windows(&windows) {}

    /// Exchanges the send counts of `sbuf` into `recv_counts`.
    template <mpi::experimental::send_buffer_v SBuf>
    void operator()(comm_op::alltoallv, SBuf const& sbuf, std::span<int> recv_counts, MPI_Comm comm) const {
        auto const&          counts = mpi::experimental::counts(sbuf);
        std::span<int const> send_counts{std::ranges::data(counts), std::ranges::size(counts)};
        _windows->get_or_create(
                    comm,
                    [comm] { return detail::one_sided_window<Sync>(comm); }
        ).exchange(send_counts, recv_counts, comm);
    }

private:
    one_sided_windows<Sync>* _windows;
};

template <one_sided_sync_tag Sync>
one_sided(one_sided_windows<Sync>&) -> one_sided<Sync>;

} // namespace kamping::v2::count_exchange
