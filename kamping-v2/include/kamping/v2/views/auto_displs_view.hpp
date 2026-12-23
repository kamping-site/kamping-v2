// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <numeric>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "kamping/v2/instrumentation.hpp"
#include "kamping/v2/kassert.hpp"
#include "kamping/v2/views/adaptor.hpp"
#include "kamping/v2/views/all.hpp"
#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/view_interface.hpp"

namespace kamping::v2 {

/// Attaches displacements computed from the counts of the wrapped buffer via an exclusive prefix sum.
///
/// The displacements are computed lazily on the first `mpi_displs()` call and recomputed after `commit_counts()`, so
/// the view can sit on top of a deferred counts buffer (`auto_counts_view`). Always reports monotonic displacements
/// (`displs_monotonic()`), which lets `resize_v_view` size the receive buffer in O(1).
///
/// @tparam Base   The wrapped buffer; must provide counts.
/// @tparam Displs The displacements storage (after all() wrapping).
/// @tparam resize If true, `Displs` is resized to the number of counts; otherwise it must already be large enough.
template <typename Base, mpi::experimental::count_range Displs, bool resize = false>
    requires mpi::experimental::has_mpi_counts<Base> && std::ranges::output_range<Displs, int>
             && (!resize || has_resize<Displs> || has_mpi_resize_for_receive<Displs>)
class auto_displs_view : public view_interface<auto_displs_view<Base, Displs, resize>> {
    Base           _base;
    mutable Displs _displs;
    mutable bool   _needs_to_compute_displs = true;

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

    template <typename R, typename C>
    auto_displs_view(R&& base, C&& displs)
        : _base(kamping::v2::all(std::forward<R>(base))),
          _displs(kamping::v2::all(std::forward<C>(displs))) {}

    template <typename R, typename C>
    auto_displs_view(kamping::v2::resize_t, R&& base, C&& displs)
        : _base(kamping::v2::all(std::forward<R>(base))),
          _displs(kamping::v2::all(std::forward<C>(displs))) {}

    constexpr Displs const& displs() const& {
        return _displs;
    }
    constexpr Displs& displs() & {
        return _displs;
    }
    constexpr Displs&& displs() && {
        return std::move(_displs);
    }

    /// Moves out the wrapped buffer and the displacements storage.
    constexpr std::pair<Base, Displs> extract() && {
        return {std::move(_base), std::move(_displs)};
    }

    /// Displacements are always computed via exclusive_scan — monotonically non-decreasing.
    constexpr bool displs_monotonic() const {
        return true;
    }

    /// Invalidates the cached displacements so they will be recomputed on the
    /// next mpi_displs() call. Called automatically when commit_counts() propagates
    /// through from an inner auto_counts_view.
    void commit_counts() {
        _needs_to_compute_displs = true;
    }

    /// @return The displacements, computing them first if the counts changed.
    std::span<int const> mpi_displs() const {
        if (_needs_to_compute_displs) {
            KAMPING_V2_REGION("kamping.displs");
            auto&& counts = mpi::experimental::counts(base());
            if constexpr (resize) {
                if (static_cast<std::ptrdiff_t>(std::ranges::size(_displs))
                    < static_cast<std::ptrdiff_t>(std::ranges::size(counts))) {
                    kamping::v2::resize_for_receive(_displs, static_cast<std::ptrdiff_t>(std::ranges::size(counts)));
                }
            }
            KAMPING_V2_ASSERT(
                static_cast<std::ptrdiff_t>(std::ranges::size(_displs))
                >= static_cast<std::ptrdiff_t>(std::ranges::size(counts))
            );
            std::exclusive_scan(std::ranges::begin(counts), std::ranges::end(counts), std::ranges::begin(_displs), 0);
            _needs_to_compute_displs = false;
        }
        return {_displs};
    }
};

template <typename R, typename C>
auto_displs_view(R&&, C&&) -> auto_displs_view<kamping::v2::all_t<R>, kamping::v2::all_t<C>>;

template <typename R, typename C>
auto_displs_view(kamping::v2::resize_t, R&&, C&&)
    -> auto_displs_view<kamping::v2::all_t<R>, kamping::v2::all_t<C>, true>;

template <typename Base, typename Displs, bool resize>
inline constexpr bool enable_borrowed_buffer<auto_displs_view<Base, Displs, resize>> =
    enable_borrowed_buffer<Base> && enable_borrowed_buffer<Displs>;

} // namespace kamping::v2

namespace kamping::v2::views {

/// Attaches displacements computed from the buffer's counts (exclusive prefix sum), lazily on first access:
/// - `buf | auto_displs` or `buf | auto_displs()`: stored in an owned `std::vector<int>`, resized as needed;
/// - `buf | auto_displs(displs)` or `auto_displs(buf, displs)`: in the caller-provided `displs`, which must already
///   be large enough;
/// - `buf | auto_displs(resize, displs)` or `auto_displs(resize, buf, displs)`: in the caller-provided `displs`,
///   resized as needed.
///
/// @code{.signature}
/// auto auto_displs();
/// template <mpi::experimental::count_range Displs> auto auto_displs(Displs&& displs);
/// template <typename Buf, mpi::experimental::count_range Displs> auto auto_displs(Buf&& buf, Displs&& displs);
/// template <mpi::experimental::count_range Displs> auto auto_displs(resize_t, Displs&& displs);
/// template <typename Buf, mpi::experimental::count_range Displs>
///     auto auto_displs(resize_t, Buf&& buf, Displs&& displs);
/// @endcode
inline constexpr struct auto_displs_fn : kamping::v2::adaptor_factory<auto_displs_fn> {
    template <typename... Args>
        requires(
            sizeof...(Args) >= 1 && sizeof...(Args) <= 2
            && !std::same_as<std::remove_cvref_t<std::tuple_element_t<0, std::tuple<Args...>>>, kamping::v2::resize_t>
        )
    constexpr auto operator()(Args&&... args) const {
        return kamping::v2::adaptor<1, decltype([](auto&& r, auto&& d) {
                                        return kamping::v2::auto_displs_view(
                                            std::forward<decltype(r)>(r),
                                            std::forward<decltype(d)>(d)
                                        );
                                    })>{}(std::forward<Args>(args)...);
    }

    template <typename... Args>
        requires(sizeof...(Args) >= 1 && sizeof...(Args) <= 2)
    constexpr auto operator()(kamping::v2::resize_t, Args&&... args) const {
        return kamping::v2::adaptor<1, decltype([](auto&& r, auto&& d) {
                                        return kamping::v2::auto_displs_view(
                                            kamping::v2::resize,
                                            std::forward<decltype(r)>(r),
                                            std::forward<decltype(d)>(d)
                                        );
                                    })>{}(std::forward<Args>(args)...);
    }

    // Defined last: it calls the overload above, whose return type must be deduced first.
    constexpr auto operator()() const {
        return (*this)(kamping::v2::resize, std::vector<int>{});
    }
} auto_displs{};

} // namespace kamping::v2::views
