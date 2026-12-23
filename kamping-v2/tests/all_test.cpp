// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#include <concepts>
#include <initializer_list>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "kamping/v2/buffer.hpp"
#include "kamping/v2/views.hpp"

namespace views = kamping::v2::views;

using kamping::v2::all_t;
using kamping::v2::owning_view;
using kamping::v2::ref_view;

template <typename T>
concept accepted_by_all = requires(T&& t) { kamping::v2::all(std::forward<T>(t)); };

namespace other_library {
struct element {};

template <typename T>
void all(T&&) {}
} // namespace other_library

TEST(AllTest, ContainersAreBorrowedOrOwned) {
    static_assert(std::same_as<all_t<std::vector<int>&>, ref_view<std::vector<int>>>);
    static_assert(std::same_as<all_t<std::vector<int> const&>, ref_view<std::vector<int> const>>);
    static_assert(std::same_as<all_t<std::vector<int>>, owning_view<std::vector<int>>>);
}

TEST(AllTest, RejectsTemporaryInitializerList) {
    // It does not own its elements, so storing it would dangle.
    static_assert(!accepted_by_all<std::initializer_list<int>>);
    static_assert(accepted_by_all<std::initializer_list<int>&>);
}

TEST(AllTest, IgnoresAllFoundByArgumentDependentLookup) {
    using elements = std::vector<other_library::element>;
    static_assert(std::same_as<all_t<elements&>, ref_view<elements>>);
}

TEST(AllTest, CopiesNamedBorrowingViews) {
    std::vector<int> data{1, 2, 3};
    std::vector<int> counts{1, 2};
    std::vector<int> displs{0, 1};

    auto variadic = data | views::with_counts(counts) | views::with_displs(displs);
    auto chunked  = variadic | views::chunked;
    auto resized  = data | views::resize;
    auto resize_v = variadic | views::resize_v;

    static_assert(std::same_as<all_t<decltype(chunked)&>, decltype(chunked)>);
    static_assert(std::same_as<all_t<decltype(resized)&>, decltype(resized)>);
    static_assert(std::same_as<all_t<decltype(resize_v)&>, decltype(resize_v)>);

    auto copy = kamping::v2::all(chunked);
    ASSERT_EQ(std::ranges::size(copy), 2u);
    EXPECT_EQ(copy[1].data(), data.data() + 1);

    // Direct initialization must copy as well, not wrap the view in itself.
    decltype(resized) resized_copy(resized);
    EXPECT_EQ(&resized_copy.underlying(), &data);
}

TEST(AllTest, RejectsNamedMoveOnlyViews) {
    // As std::views::all: naming a view that owns its data requires std::move or ref_view.
    using standard = decltype(std::vector<int>{} | std::views::take(2));
    using resized  = decltype(std::vector<int>{} | views::resize);

    static_assert(!accepted_by_all<standard&>);
    static_assert(!accepted_by_all<resized&>);
    static_assert(!accepted_by_all<resized const&>);
    static_assert(std::same_as<all_t<standard>, standard>);
    static_assert(std::same_as<all_t<resized>, resized>);
}

TEST(AllTest, NamedOwningViewIsBorrowedOrMovedExplicitly) {
    auto  buf  = std::vector<int>{1, 2, 3} | views::resize;
    auto* data = buf.underlying().data();

    auto borrowed = ref_view(buf) | views::with_type(MPI_INT);
    EXPECT_EQ(borrowed.underlying().data(), data);
    EXPECT_EQ(buf.underlying().data(), data);

    auto moved = std::move(buf) | views::with_type(MPI_INT);
    EXPECT_EQ(moved.underlying().data(), data);
}

TEST(AllTest, RejectsNamedViewsThatOwnTheirCounts) {
    std::vector<int> data{1, 2, 3};
    auto             view = data | views::with_counts(std::vector<int>{3});
    static_assert(!accepted_by_all<decltype(view)&>);
    static_assert(accepted_by_all<decltype(view)>);
}

TEST(AllTest, RejectsConstRvaluesThatCannotBeMoved) {
    static_assert(!accepted_by_all<owning_view<std::vector<int>> const>);
}

TEST(AllTest, RefViewOfConstSpan) {
    // std::span is constructible from ranges, including ref_view itself.
    std::vector<int>     data{1, 2, 3};
    std::span<int> const span(data);
    auto                 view = ref_view(span) | views::with_type(MPI_INT);
    EXPECT_EQ(kamping::v2::count(view), 3);
    EXPECT_EQ(kamping::v2::ptr(view), data.data());

    ref_view<std::vector<int> const> read_only{data};
    EXPECT_EQ(&read_only.base(), &data);
    static_assert(!std::constructible_from<ref_view<std::vector<int> const>, std::vector<int>>);
}
