// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>

#include "kamping/v2/views/concepts.hpp"
#include "kamping/v2/views/view_interface.hpp"

namespace kamping::v2 {

/// Non-owning view over an lvalue. T is unconstrained — supports both ranges and
/// non-range buffer types (e.g. a struct with mpi_ptr()/mpi_count() but no begin()/end()).
/// All MPI protocol methods (mpi_ptr, mpi_count, mpi_type, mpi_resize_for_receive, ...)
/// are forwarded automatically via view_interface.
template <typename T>
class ref_view : public view_interface<ref_view<T>> {
    T* r_;

public:
    // A template, so that only an lvalue of the type itself is accepted. A plain `T const&` would also accept what
    // converts to T, e.g. this ref_view if T is a std::span, and checking that makes the constraints recursive.
    template <typename U>
        requires std::is_convertible_v<U*, T*>
    constexpr explicit ref_view(U& r) noexcept : r_(std::addressof(r)) {}

    /// @return The referenced object.
    constexpr T& base() const noexcept {
        return *r_;
    }
};

template <typename T>
ref_view(T&) -> ref_view<T>;

/// Owning view over an rvalue. Moves the object in and owns it.
/// Same protocol forwarding as ref_view via view_interface.
/// Like `std::ranges::owning_view`, does not accept a `std::initializer_list`, which does not own its elements.
template <std::movable T>
    requires(!detail::is_initializer_list<T>)
class owning_view : public view_interface<owning_view<T>> {
    T r_;

public:
    constexpr explicit owning_view(T&& r) noexcept(std::is_nothrow_move_constructible_v<T>) : r_(std::move(r)) {}

    owning_view(owning_view const&)            = delete;
    owning_view& operator=(owning_view const&) = delete;
    owning_view(owning_view&&)                 = default;
    owning_view& operator=(owning_view&&)      = default;

    /// @return The owned object.
    constexpr T& base() & noexcept {
        return r_;
    }
    constexpr T const& base() const& noexcept {
        return r_;
    }
    constexpr T&& base() && noexcept {
        return std::move(r_);
    }
};

/// Wraps a value in the appropriate view. Follows `std::views::all`, extended to non-range buffers:
///   - view (standard or kamping): a named view is copied, a temporary one is moved.
///   - any other lvalue → ref_view
///   - any other rvalue → owning_view, except std::initializer_list, which is rejected
///
/// A named view that cannot be copied, because it owns its data (or counts, displacements, ...), is rejected. Pass it
/// with `std::move`, or refer to it with `ref_view(v)`.
template <typename R>
    requires(
        (std::is_lvalue_reference_v<R> && !kamping::v2::view<std::remove_cvref_t<R>>)
        || (std::constructible_from<std::remove_cvref_t<R>, R> && !detail::is_initializer_list<std::remove_cvref_t<R>>)
    )
constexpr auto all(R&& r) {
    using T = std::remove_cvref_t<R>;
    if constexpr (kamping::v2::view<T>)
        // No extra wrapping, which would run into constraint circularity bugs in libc++ for standard views.
        return T(std::forward<R>(r));
    else if constexpr (std::is_lvalue_reference_v<R>)
        return ref_view<std::remove_reference_t<R>>{r};
    else
        return owning_view<T>{std::forward<R>(r)};
}

/// The view type all() wraps an `R` in.
template <typename R>
using all_t = decltype(kamping::v2::all(std::declval<R>()));

// ref_view is non-owning, so always borrowed; owning_view owns its data, so it keeps the default (not borrowed).
template <typename T>
inline constexpr bool enable_borrowed_buffer<ref_view<T>> = true;

template <typename T>
inline constexpr bool detail::is_ref_view<ref_view<T>> = true;

} // namespace kamping::v2
