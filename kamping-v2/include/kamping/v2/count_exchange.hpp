// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <concepts>
#include <span>
#include <type_traits>

#include <mpi.h>

#include "kamping/v2/comm_op.hpp"
#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/ref_single_view.hpp"
#include "mpi/buffer.hpp"
#include "mpi/collectives/allgather.hpp"
#include "mpi/collectives/alltoall.hpp"

/// @file
/// Count exchange strategies: how `infer()` moves the send counts of a variadic operation to the receiving side, to
/// fill the deferred counts of the receive buffer (e.g. `views::auto_counts`).
///
/// A strategy is a function object, called by `infer()` as
///
///     strategy(comm_op::alltoallv{}, sbuf, recv_counts, comm);
///     strategy(comm_op::allgatherv{}, sbuf, recv_counts, comm);
///
/// where `recv_counts` is a `std::span<int>` with one entry per rank, to be filled with the counts this rank receives.
/// A strategy implements the operations it supports and must be called on all ranks of `comm`, like the operation
/// itself. The receive buffer chooses the strategy (see `count_exchange_of()`); by default, it is
/// `count_exchange::collective`.

namespace kamping::v2 {

/// @brief `S` can exchange the counts of operation `Op` with send buffer `SBuf` (see count_exchange.hpp).
template <typename S, typename Op, typename SBuf>
concept count_exchange_for = std::invocable<S&, Op, SBuf const&, std::span<int>, MPI_Comm>;

namespace count_exchange {

/// @brief Exchanges the counts with the collective that mirrors the operation: `MPI_Alltoall` for alltoallv,
/// `MPI_Allgather` for allgatherv. The default strategy.
struct collective {
    /// Alltoalls the send counts of `sbuf` into `recv_counts`.
    template <mpi::experimental::send_buffer_v SBuf>
    void operator()(comm_op::alltoallv, SBuf const& sbuf, std::span<int> recv_counts, MPI_Comm comm) const {
        mpi::experimental::alltoall(mpi::experimental::counts(sbuf), recv_counts, comm);
    }

    /// Allgathers the send count of `sbuf` into `recv_counts`.
    template <mpi::experimental::send_buffer SBuf>
    void operator()(comm_op::allgatherv, SBuf const& sbuf, std::span<int> recv_counts, MPI_Comm comm) const {
        int send_count = static_cast<int>(mpi::experimental::count(sbuf));
        mpi::experimental::allgather(v2::views::ref_single(send_count), recv_counts, comm);
    }
};

} // namespace count_exchange

/// @brief Customization point to choose the count exchange of a buffer type you do not own.
///
/// Specialize it with a static member `count_exchange(T&)` returning the strategy. Takes precedence over a
/// `mpi_count_exchange()` member.
template <typename T>
struct count_exchange_traits {};

/// @brief `T` chooses a count exchange: through a `count_exchange_traits<T>` specialization or a `mpi_count_exchange()`
/// member (also forwarded through views).
template <typename T>
concept chooses_count_exchange = requires(T& t) { count_exchange_traits<std::remove_cvref_t<T>>::count_exchange(t); }
                                 || kamping::v2::has_mpi_count_exchange<T>;

/// @brief Returns the count exchange strategy chosen by `buf`: `count_exchange_traits<T>::count_exchange(buf)` if
/// specialized, else `buf.mpi_count_exchange()` (forwarded through views, see `views::with_count_exchange`), else
/// `count_exchange::collective{}`.
template <typename Buf>
decltype(auto) count_exchange_of(Buf& buf) {
    using traits = count_exchange_traits<std::remove_cvref_t<Buf>>;
    if constexpr (requires { traits::count_exchange(buf); }) {
        return traits::count_exchange(buf);
    } else if constexpr (kamping::v2::has_mpi_count_exchange<Buf>) {
        return buf.mpi_count_exchange();
    } else {
        return count_exchange::collective{};
    }
}

} // namespace kamping::v2
