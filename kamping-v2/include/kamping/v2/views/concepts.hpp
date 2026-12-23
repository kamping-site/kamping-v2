// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <concepts>
#include <initializer_list>
#include <ranges>
#include <type_traits>

#include <mpi.h>
#include <mpi/buffer.hpp>

namespace kamping::v2 {

namespace detail {
template <typename T>
inline constexpr bool is_initializer_list = false;
template <typename T>
inline constexpr bool is_initializer_list<std::initializer_list<T>> = true;
} // namespace detail

/// A buffer whose mpi_displs() are guaranteed to be monotonically non-decreasing
/// (e.g. computed via exclusive_scan). When true, resize_v_view can use the O(1)
/// tight bound displs.back()+counts.back() instead of the O(p) max formula.
template <typename T>
concept has_monotonic_displs = requires(T const& t) {
    { t.displs_monotonic() } -> std::convertible_to<bool>;
};

/// A type that participates in the commit_counts() protocol.
/// Calling commit_counts() signals that the counts buffer has been fully written
/// by MPI and any cached derived state (e.g. displacements) should be invalidated.
template <typename T>
concept has_commit_counts = requires(T& t) { t.commit_counts(); };

/// Recv buffer whose size is not known upfront and is determined by infer().
/// The collective calls set_recv_count(n) after inferring n; the view then
/// lazily resizes on first mpi_ptr() access.
template <typename T>
concept deferred_recv_buf = requires(T& t, std::ptrdiff_t n) { t.set_recv_count(n); };

/// A type that participates in the set_comm_size() protocol: infer() tells it the communicator size before the
/// per-rank counts are exchanged.
template <typename T>
concept has_set_comm_size = requires(T& t, int n) { t.set_comm_size(n); };

/// Recv buffer for variadic collectives whose per-rank counts are not known upfront.
/// The infer() protocol:
///   1. set_comm_size(comm_size)       — pre-allocate the counts buffer
///   2. MPI writes into mpi_counts()   — fill per-rank counts directly
///   3. commit_counts()               — signal counts are ready; invalidate cached state
template <typename T>
concept deferred_recv_buf_v =
    mpi::experimental::has_mpi_counts_mutable<T> && has_commit_counts<T> && has_set_comm_size<T>;

/// A buffer that chooses how the counts of a variadic operation are exchanged through a `mpi_count_exchange()` member
/// (see `count_exchange_of()` and `views::with_count_exchange`).
template <typename T>
concept has_mpi_count_exchange = requires(T& t) { t.mpi_count_exchange(); };

/// @brief Customization point to choose the count exchange of a buffer type you do not own.
///
/// Specialize it with a static member `count_exchange(T&)` returning the strategy. Takes precedence over a
/// `mpi_count_exchange()` member, and is kept when the buffer is wrapped by views.
template <typename T>
struct count_exchange_traits {};

/// A buffer type with a `count_exchange_traits` specialization.
template <typename T>
concept has_count_exchange_traits =
    requires(T& t) { count_exchange_traits<std::remove_cvref_t<T>>::count_exchange(t); };

/// @brief `T` chooses a count exchange: through a `count_exchange_traits<T>` specialization or a `mpi_count_exchange()`
/// member. Views forward both (see `view_interface`).
template <typename T>
concept chooses_count_exchange = has_count_exchange_traits<T> || has_mpi_count_exchange<T>;

namespace detail {
/// The count exchange chosen by `buf`: its `count_exchange_traits`, else its `mpi_count_exchange()` member.
template <chooses_count_exchange Buf>
decltype(auto) chosen_count_exchange(Buf& buf) {
    if constexpr (has_count_exchange_traits<Buf>) {
        return count_exchange_traits<std::remove_cvref_t<Buf>>::count_exchange(buf);
    } else {
        return buf.mpi_count_exchange();
    }
}
} // namespace detail

/// A deferred receive buffer with a `materialize()` member (`resize_view`, `resize_v_view`), which resizes the
/// container up front instead of when its data pointer is first accessed. Called by the free function `materialize()`.
template <typename T>
concept has_materialize = requires(T& t) { t.materialize(); };

namespace detail {
/// Calls `materialize()` on a deferred receive buffer. The step that views need of the buffer they wrap.
template <typename T>
constexpr void materialize_deferred(T& buf) {
    if constexpr (has_materialize<T> && (deferred_recv_buf<T> || deferred_recv_buf_v<T>)) {
        buf.materialize();
    }
}
} // namespace detail

/// @brief Performs everything that the views of a send or receive buffer otherwise postpone until first use.
///
/// Afterwards, `count()`, `ptr()`, `counts()` and `displs()` of `buf` have their final values, and accessing them
/// through a `const` buffer only reads. Use it before several threads share a buffer, or in custom collectives that
/// need the displacements or the data pointer before the exchange:
///
/// - deferred receive buffers (`views::resize`, `views::resize_v`, `auto_recv`, `auto_recv_v`) resize the container;
/// - `views::auto_displs` computes the displacements;
/// - send buffers that copy the data (`views::flatten_v`, `views::serialize`, `views::kokkos`) make the copy.
///
/// On a buffer without such views, e.g. a container, it has no effect. Calling it again, or before passing the buffer
/// to an operation, is harmless.
///
/// What the buffer needs to know has to be set before, as `infer()` does it: the count of a deferred receive buffer
/// (`set_recv_count()`, or `set_comm_size()`, the counts and `commit_counts()`), and the communicator size of a
/// deferred send buffer (`set_comm_size()`).
///
/// @param buf The buffer, modified in place.
template <typename T>
constexpr void materialize(T&& buf) {
    detail::materialize_deferred(buf);
    // Views compute on first access, also through a const buffer.
    auto const& accessed = buf;
    if constexpr (mpi::experimental::has_mpi_counts<T>) {
        static_cast<void>(mpi::experimental::counts(accessed));
    }
    if constexpr (mpi::experimental::has_mpi_displs<T>) {
        static_cast<void>(mpi::experimental::displs(accessed));
    }
    if constexpr (requires { mpi::experimental::ptr(accessed); }) {
        static_cast<void>(mpi::experimental::ptr(accessed));
    }
}

/// Send buffer for variadic collectives whose per-rank counts depend on the
/// communicator size (e.g. a sparse or flattened source where ranks not present
/// in the input must receive a count of 0). The infer() protocol calls
/// set_comm_size(comm_size) before reading mpi_counts()/mpi_displs(), giving the
/// buffer a chance to lay out its counts/displs/data across all comm_size ranks.
///
/// Unlike deferred_recv_buf_v, the counts are produced *by the buffer* rather than
/// written by MPI, so no mutable mpi_counts()/commit_counts() is required.
template <typename T>
concept deferred_send_buf_v = mpi::experimental::send_buffer_v<T> && has_set_comm_size<T>;

/// Opt-in trait for non-owning buffer types, mirroring std::ranges::enable_borrowed_range.
///
/// A "borrowed" buffer does not own its data: the underlying memory is managed externally and outlives the buffer
/// object. Non-blocking operations use this to decide whether the buffer has to be handed back on completion (see
/// iresult). The default covers any std::ranges::borrowed_range (e.g. std::span); kamping views propagate
/// borrowedness from their base.
///
/// @code
/// template <>
/// inline constexpr bool kamping::v2::enable_borrowed_buffer<MyView> = true;
/// @endcode
template <typename T>
inline constexpr bool enable_borrowed_buffer = std::ranges::borrowed_range<T>;

/// A buffer that does not own its data; see `enable_borrowed_buffer`.
template <typename T>
concept borrowed_buffer = enable_borrowed_buffer<std::remove_cvref_t<T>>;

/// Trait controlling whether infer() uses matched probing (MPI_Mprobe / MPI_Mrecv)
/// for a deferred recv buffer.  Defaults to `true`.  Set to `false` for buffer
/// types whose MPI implementation does not support GPU-aware matched receives
/// (e.g. `thrust::device_vector` with Intel MPI); infer() then falls back to a
/// plain MPI_Probe followed by a regular MPI_Recv.
///
/// Propagates automatically through kamping view layers — see view_interface.hpp.
///
/// To opt out a custom buffer type:
/// @code
///   template <>
///   inline constexpr bool kamping::v2::supports_matched_probe<MyGpuBuffer> = false;
/// @endcode
template <typename T>
inline constexpr bool supports_matched_probe = true;

} // namespace kamping::v2
