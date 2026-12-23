// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <concepts>
#include <ranges>
#include <type_traits>

#include <mpi.h>

#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/payload.hpp"

// MSVC applies the empty base optimization to at most one empty base unless asked to.
#if defined(_MSC_VER)
    #define KAMPING_V2_EMPTY_BASES __declspec(empty_bases)
#else
    #define KAMPING_V2_EMPTY_BASES
#endif

namespace kamping::v2 {

// ──────────────────────────────────────────────────────────────────────────────
// View adaptor tags
// ──────────────────────────────────────────────────────────────────────────────

/// Tag type selecting the resizing variant of a view factory, e.g. `views::auto_counts(resize, counts)`.
struct resize_t {};
/// Selects the resizing variant of a view factory: `views::auto_counts(resize, counts)` resizes the caller-provided
/// `counts`, instead of requiring them to be large enough.
inline constexpr resize_t resize{};

/// Tag type for displacements that are monotonically non-decreasing; see @ref monotonic.
struct monotonic_t {};
/// Declares caller-provided displacements as monotonically non-decreasing, e.g. computed by a prefix sum:
/// `views::with_displs(monotonic, displs)`. Then `views::resize_v` sizes the receive buffer from the last
/// displacement and count, in O(1), instead of scanning all of them.
inline constexpr monotonic_t monotonic{};

// ──────────────────────────────────────────────────────────────────────────────
// Resize helpers
// ──────────────────────────────────────────────────────────────────────────────

/// Tag base of all kamping views, used to recognize them (see @ref view and all()).
struct view_interface_base {};

/// A type that is a "view" in the kamping sense: either a std::ranges::view
/// (lightweight, copyable, e.g. std::span) or a kamping view (derived from
/// view_interface_base — may be owning and non-copyable like owning_view).
/// Mirrors the role of the std::ranges::view concept but extended for kamping.
template <typename T>
concept view = std::ranges::view<T> || std::derived_from<T, view_interface_base>;

/// Type implements the custom MPI resize protocol (preferred over plain resize()). Implementations must follow the
/// contract of `resize_for_receive`: keep the values of the first min(old size, n) elements.
template <typename T>
concept has_mpi_resize_for_receive = requires(T& t, std::ptrdiff_t n) { t.mpi_resize_for_receive(n); };

/// Type is a standard resizable container (e.g. std::vector).
template <typename T>
concept has_resize = requires(T& t, std::size_t n) { t.resize(n); };

/// Resize t to hold n MPI elements before a receive. Dispatches to:
///   1. t.mpi_resize_for_receive(n) — custom protocol (e.g. resize_and_overwrite, NUMA alloc)
///   2. t.resize(n)                 — standard containers
///
/// **Contract.** The elements [0, min(old size, n)) keep their values; new elements are unspecified (they may be
/// left uninitialized, which is what custom protocols are for). Like a receive, which only writes the range it has
/// data for, a resize only touches what it has to. This allows growing a buffer that already holds received data,
/// e.g. to receive further messages behind it. std::vector::resize, std::string::resize_and_overwrite and
/// Kokkos::resize all behave this way.
template <has_mpi_resize_for_receive T>
void resize_for_receive(T& t, std::ptrdiff_t n) {
    t.mpi_resize_for_receive(n);
}

/// Resizes the standard container `t` to `n` elements before a receive; see the overload above for the contract.
template <typename T>
    requires(!has_mpi_resize_for_receive<T>) && has_resize<T>
void resize_for_receive(T& t, std::ptrdiff_t n) {
    t.resize(static_cast<std::size_t>(n));
}

// ──────────────────────────────────────────────────────────────────────────────
// view_interface CRTP base
// ──────────────────────────────────────────────────────────────────────────────

namespace detail {
template <typename D>
concept has_base_range = requires(D& d) {
    { d.base() } -> std::ranges::range;
};

template <typename D>
concept has_const_base_range = requires(D const& d) {
    { d.base() } -> std::ranges::range;
};

template <typename D>
concept has_base = requires(D& d) { d.base(); };

template <typename D>
concept has_const_base = requires(D const& d) { d.base(); };

// Whether T is a ref_view, i.e. only refers to its base. Specialized in all.hpp, where ref_view is defined.
template <typename T>
inline constexpr bool is_ref_view = false;
} // namespace detail

/// Forwards the members of the buffer protocol (`mpi_type()`, `mpi_count()`, `mpi_ptr()`, `mpi_counts()`,
/// `mpi_displs()`, ...) to `Derived::base()`. A forwarder only exists if the wrapped buffer provides the member.
/// Part of @ref view_interface.
template <typename Derived>
struct buffer_protocol_forwarding {
private:
    constexpr Derived& derived_view() noexcept {
        return static_cast<Derived&>(*this);
    }

    constexpr Derived const& derived_view() const noexcept {
        return static_cast<Derived const&>(*this);
    }

public:
    template <typename Self = Derived>
    auto mpi_type() const
        requires mpi::experimental::has_mpi_type<decltype(std::declval<Self const&>().base())>
    {
        return mpi::experimental::type(derived_view().base());
    }

    /// Forwards the value-type channel (kamping::v2::value_type(), not mpi::experimental::type())
    /// from base(), so a with_value_type annotation survives further wrapping
    /// (e.g. `... | with_value_type(dt) | resize`).
    template <typename Self = Derived>
    auto mpi_value_type() const
        requires kamping::v2::has_mpi_value_type<decltype(std::declval<Self const&>().base())>
    {
        return kamping::v2::value_type(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr auto mpi_count() const
        requires mpi::experimental::has_mpi_count<decltype(std::declval<Self const&>().base())>
    {
        return mpi::experimental::count(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr auto mpi_ptr()
        requires mpi::experimental::has_mpi_ptr<decltype(std::declval<Self&>().base())>
    {
        return mpi::experimental::ptr(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr auto mpi_ptr() const
        requires mpi::experimental::has_mpi_ptr<decltype(std::declval<Self const&>().base())>
    {
        return mpi::experimental::ptr(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr decltype(auto) mpi_counts()
        requires mpi::experimental::has_mpi_counts_mutable<decltype(std::declval<Self&>().base())>
    {
        return mpi::experimental::counts(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr decltype(auto) mpi_counts() const
        requires mpi::experimental::has_mpi_counts<decltype(std::declval<Self const&>().base())>
    {
        return mpi::experimental::counts(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr decltype(auto) mpi_displs() const
        requires mpi::experimental::has_mpi_displs<decltype(std::declval<Self const&>().base())>
    {
        return mpi::experimental::displs(derived_view().base());
    }

    template <typename Self = Derived>
    constexpr bool displs_monotonic() const
        requires kamping::v2::has_monotonic_displs<decltype(std::declval<Self const&>().base())>
    {
        return derived_view().base().displs_monotonic();
    }
};

/// Forwards the members of the deferred buffer protocols (`set_recv_count()`, `set_comm_size()`, `commit_counts()`,
/// `mpi_resize_for_receive()`, `materialize()`) and the chosen count exchange (`mpi_count_exchange()`) to
/// `Derived::base()`, so a deferred buffer stays deferred when wrapped by further views. A forwarder only exists if the
/// wrapped buffer provides the member. Part of @ref view_interface.
template <typename Derived>
struct deferred_protocol_forwarding {
private:
    constexpr Derived& derived_view() noexcept {
        return static_cast<Derived&>(*this);
    }

    constexpr Derived const& derived_view() const noexcept {
        return static_cast<Derived const&>(*this);
    }

public:
    template <typename Self = Derived>
    void mpi_resize_for_receive(std::ptrdiff_t n)
        requires(
            kamping::v2::has_mpi_resize_for_receive<decltype(std::declval<Self&>().base())>
            || kamping::v2::has_resize<decltype(std::declval<Self&>().base())>
        )
    {
        kamping::v2::resize_for_receive(derived_view().base(), n);
    }

    template <typename Self = Derived>
    void commit_counts()
        requires kamping::v2::has_commit_counts<decltype(std::declval<Self&>().base())>
    {
        derived_view().base().commit_counts();
    }

    /// Forwards eager realization to the wrapped base, so a deferred resizing view (resize_view /
    /// resize_v_view) can still be materialized when nested inside other view layers. Use the
    /// free function kamping::v2::materialize() rather than calling this directly.
    template <typename Self = Derived>
    void materialize()
        requires kamping::v2::has_materialize<decltype(std::declval<Self&>().base())>
    {
        derived_view().base().materialize();
    }

    /// Forwards the count exchange chosen by the wrapped buffer, through its `count_exchange_traits` or its
    /// `mpi_count_exchange()` member (see `views::with_count_exchange`).
    template <typename Self = Derived>
    decltype(auto) mpi_count_exchange()
        requires kamping::v2::chooses_count_exchange<decltype(std::declval<Self&>().base())>
    {
        return kamping::v2::detail::chosen_count_exchange(derived_view().base());
    }

    template <typename Self = Derived>
    void set_comm_size(int n)
        requires kamping::v2::has_set_comm_size<decltype(std::declval<Self&>().base())>
    {
        derived_view().base().set_comm_size(n);
    }

    /// Forwards the single-count deferred protocol (set_recv_count) so a resize_view
    /// nested inside other view layers stays a deferred_recv_buf.
    template <typename Self = Derived>
    void set_recv_count(std::ptrdiff_t n)
        requires kamping::v2::deferred_recv_buf<std::remove_cvref_t<decltype(std::declval<Self&>().base())>>
    {
        derived_view().base().set_recv_count(n);
    }
};

/// CRTP base of all kamping views.
///
/// `Derived` implements `base()`, returning the wrapped buffer. view_interface forwards the range interface, the buffer
/// protocol (@ref buffer_protocol_forwarding) and the deferred buffer protocols (@ref deferred_protocol_forwarding) to
/// it, so a view only implements the members it changes. A forwarder only exists if the wrapped buffer provides the
/// member.
template <typename Derived>
struct KAMPING_V2_EMPTY_BASES view_interface : public view_interface_base,
                                               public std::ranges::view_interface<Derived>,
                                               public buffer_protocol_forwarding<Derived>,
                                               public deferred_protocol_forwarding<Derived> {
    constexpr Derived& derived() noexcept {
        return static_cast<Derived&>(*this);
    }

    constexpr Derived const& derived() const noexcept {
        return static_cast<Derived const&>(*this);
    }

    template <typename Self = Derived>
    constexpr auto begin()
        requires detail::has_base_range<Self>
    {
        return std::ranges::begin(derived().base());
    }

    template <typename Self = Derived>
    constexpr auto end()
        requires detail::has_base_range<Self>
    {
        return std::ranges::end(derived().base());
    }

    template <typename Self = Derived>
    constexpr auto begin() const
        requires detail::has_const_base_range<Self>
    {
        return std::ranges::begin(derived().base());
    }

    template <typename Self = Derived>
    constexpr auto end() const
        requires detail::has_const_base_range<Self>
    {
        return std::ranges::end(derived().base());
    }

    /// Returns the container (or other buffer) at the bottom of a chain of views, e.g. the `std::vector` in
    /// `std::vector<int>{} | views::resize`.
    ///
    /// Use it to get your container back from the result of an operation. On an lvalue, a reference to the container
    /// is returned. On an rvalue, a container owned by the view is moved out, and a borrowed one (which was passed as
    /// an lvalue) is returned by reference and left untouched:
    ///
    /// @code
    /// std::vector<int> data = kamping::v2::recv(std::vector<int>{} | views::resize, source, comm).underlying();
    /// auto [_, recv] = kamping::v2::allgatherv(local, kamping::v2::auto_recv_v<int>(), comm);
    /// std::vector<int>& all = recv.underlying();
    /// @endcode
    constexpr auto& underlying() &
        requires detail::has_base<Derived>
    {
        if constexpr (std::derived_from<std::remove_cvref_t<decltype(derived().base())>, view_interface_base>) {
            return derived().base().underlying();
        } else {
            return derived().base();
        }
    }

    /// Like the overload above, for a `const` view.
    constexpr auto const& underlying() const&
        requires detail::has_const_base<Derived>
    {
        if constexpr (std::derived_from<std::remove_cvref_t<decltype(derived().base())>, view_interface_base>) {
            return derived().base().underlying();
        } else {
            return derived().base();
        }
    }

    /// Like the overload above, for an rvalue view: moves the container out, without copying it, if the view owns it.
    /// Returns a reference to a borrowed container.
    constexpr decltype(auto) underlying() &&
        requires detail::has_base<Derived>
    {
        if constexpr (detail::is_ref_view<Derived>) {
            // The container belongs to someone else and outlives this view: do not move from it.
            return derived().underlying();
        } else if constexpr (std::derived_from<std::remove_cvref_t<decltype(derived().base())>, view_interface_base>) {
            return std::move(derived().base()).underlying();
        } else {
            // By value: a reference would point into this expiring view.
            return std::remove_cvref_t<decltype(derived().base())>(std::move(derived().base()));
        }
    }
};

#undef KAMPING_V2_EMPTY_BASES

// Propagate supports_matched_probe through kamping view layers one step at a time via base().
// Using base() rather than underlying() ensures intermediate views (e.g. thrust_view
// with supports_matched_probe=false) are not skipped. Explicit per-type specializations
// (e.g. thrust_view) take priority over this partial specialization.
template <typename T>
    requires std::derived_from<T, view_interface_base> && detail::has_base<T>
inline constexpr bool supports_matched_probe<T> =
    supports_matched_probe<std::remove_cvref_t<decltype(std::declval<T&>().base())>>;

} // namespace kamping::v2
