// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <functional>
#include <type_traits>
#include <utility>

#include "kamping/v2/views/adaptor.hpp"
#include "kamping/v2/views/all.hpp"
#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/view_interface.hpp"

namespace kamping::v2 {

/// @brief Variadic receive buffer with deferred counts that are exchanged with the strategy `Strategy` instead of the
/// default `count_exchange::collective` (see count_exchange.hpp). Created by `views::with_count_exchange`.
///
/// The view only names the strategy; `infer()` calls it, on all ranks, when the operation runs. `Strategy` is the
/// stored strategy, or a `std::reference_wrapper` to a move-only strategy the view borrows.
template <typename Base, typename Strategy>
    requires kamping::v2::deferred_recv_buf_v<Base>
class with_count_exchange_view : public view_interface<with_count_exchange_view<Base, Strategy>> {
    Base     _base;
    Strategy _strategy;

public:
    constexpr Base const& base() const& noexcept {
        return _base;
    }
    constexpr Base& base() & noexcept {
        return _base;
    }
    constexpr Base&& base() && noexcept {
        return std::move(_base);
    }

    /// Wraps `base` and stores `strategy` (moved from an rvalue, copied from an lvalue).
    template <typename R, typename S>
    with_count_exchange_view(R&& base, S&& strategy)
        : _base(kamping::v2::all(std::forward<R>(base))),
          _strategy(std::forward<S>(strategy)) {}

    /// The chosen strategy; called by `infer()` through `count_exchange_of()`.
    std::unwrap_reference_t<Strategy>& mpi_count_exchange() noexcept {
        return _strategy;
    }
};

template <typename R, typename S>
with_count_exchange_view(R&&, S&&) -> with_count_exchange_view<kamping::v2::all_t<R>, std::remove_cvref_t<S>>;

template <typename Base, typename Strategy>
inline constexpr bool enable_borrowed_buffer<with_count_exchange_view<Base, Strategy>> = enable_borrowed_buffer<Base>;

namespace detail {
struct with_count_exchange_fn {
    // An rvalue strategy is moved into the view, a copyable lvalue copied. A move-only lvalue bound by a partial
    // application arrives as a std::reference_wrapper (see `adaptor`) and is borrowed.
    template <typename R, typename S>
    auto operator()(R&& r, S&& strategy) const {
        return with_count_exchange_view<kamping::v2::all_t<R>, std::remove_cvref_t<S>>(
            std::forward<R>(r),
            std::forward<S>(strategy)
        );
    }
};
} // namespace detail

} // namespace kamping::v2

namespace kamping::v2::views {

/// Chooses how the deferred counts of a variadic receive buffer are exchanged, instead of the default collective
/// (see count_exchange.hpp). Stack it anywhere above the deferred counts:
///
///     recv | views::auto_counts | views::with_count_exchange(strategy) | views::auto_displs
///     views::auto_recv_v<T>() | views::with_count_exchange(strategy)
///
/// All ranks must choose the same strategy for an operation.
///
/// Supported by alltoallv and allgatherv. On gatherv it is a compile error: only root has a receive buffer, so the
/// other ranks could not take part in a strategy chosen by it, and `MPI_Gather` already moves exactly one count per
/// rank, which leaves an alternative exchange nothing to save.
///
/// @code{.signature}
/// template <typename Strategy> auto with_count_exchange(Strategy&& strategy);
/// @endcode
inline constexpr kamping::v2::adaptor<1, kamping::v2::detail::with_count_exchange_fn> with_count_exchange{};

} // namespace kamping::v2::views
