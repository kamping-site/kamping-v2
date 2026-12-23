// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

/// @file
/// Check used in assertions: whether the blocks of a variadic buffer lie within the memory of its container.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <ranges>
#include <type_traits>

#include <mpi.h>
#include <mpi/buffer.hpp>
#include <mpi/comm.hpp>
#include <mpi/datatype.hpp>
#include <mpi/error.hpp>

#include "kamping/v2/views/view_interface.hpp"

namespace kamping::v2::detail {

/// The container below all kamping views of `buf`, or `buf` itself.
template <typename T>
constexpr auto const& storage_of(T const& buf) {
    if constexpr (std::derived_from<T, view_interface_base> && has_const_base<T>) {
        return storage_of(buf.base());
    } else {
        return buf;
    }
}

/// A container that allocates its own memory, like std::vector. MPI allows a buffer to use all of the array it points
/// into ("sequential storage", MPI-4.1, Section 5.1.12). For a std::span, or a std::array that is part of a larger
/// object, that array may be larger than the range itself.
template <typename T>
concept allocating_container =
    std::ranges::contiguous_range<T const> && std::ranges::sized_range<T const> && has_resize<T>;

/// Whether `comm` is an inter-communicator.
inline bool is_inter_communicator(MPI_Comm comm) {
    int is_inter = 0;
    int err      = MPI_Comm_test_inter(comm, &is_inter);
    if (err != MPI_SUCCESS) {
        throw mpi::experimental::mpi_error(err);
    }
    return is_inter != 0;
}

/// The number of blocks of a variadic operation on `comm`: the size of the group on the other side.
inline int num_blocks(MPI_Comm comm) {
    if (!is_inter_communicator(comm)) {
        return mpi::experimental::comm_view{comm}.size();
    }
    int size = 0;
    int err  = MPI_Comm_remote_size(comm, &size);
    if (err != MPI_SUCCESS) {
        throw mpi::experimental::mpi_error(err);
    }
    return size;
}

/// Whether the calling process is the root, whose variadic buffer is significant in a rooted operation.
inline bool is_root(int root, MPI_Comm comm) {
    if (is_inter_communicator(comm)) {
        return root == MPI_ROOT;
    }
    return root == mpi::experimental::comm_view{comm}.rank();
}

/// Whether all bytes that MPI accesses through the variadic buffer `buf` belong to the container below its views. True
/// if this cannot be told, because the buffer does not refer to a container that allocates its own memory.
///
/// Block i starts at `ptr + displs[i] * extent`, and its entries are `extent` apart (MPI-4.1, Sections 6.5 to 6.8). An
/// entry accesses the bytes from `true_lb` to `true_lb + true_extent` (Section 5.1.8). Empty blocks access nothing.
///
/// Accesses the data pointer, so views that resize the container do so now instead of in the MPI call that follows.
template <typename T>
bool layout_fits_storage(T& buf, MPI_Comm comm) {
    if constexpr (allocating_container<std::remove_cvref_t<decltype(storage_of(buf))>>) {
        auto const* const ptr = reinterpret_cast<std::byte const*>(mpi::experimental::ptr(buf));

        auto const&       storage       = storage_of(buf);
        auto const* const storage_begin = reinterpret_cast<std::byte const*>(std::ranges::data(storage));
        auto const        storage_bytes =
            static_cast<MPI_Aint>(std::ranges::size(storage) * sizeof(std::ranges::range_value_t<decltype(storage)>));
        if (std::less<>{}(ptr, storage_begin) || std::less<>{}(storage_begin + storage_bytes, ptr)) {
            return true; // The pointer comes from elsewhere.
        }
        auto const offset = static_cast<MPI_Aint>(ptr - storage_begin);

        MPI_Datatype const type = mpi::experimental::type(buf);
        if (type == MPI_DATATYPE_NULL) {
            return true; // Reported by MPI.
        }
        mpi::experimental::datatype_view const type_view{type};
        if (type_view.size() == 0) {
            return true;
        }
        MPI_Aint const extent      = type_view.extent();
        MPI_Aint       true_lb     = 0;
        MPI_Aint       true_extent = 0;
        int            err         = MPI_Type_get_true_extent(type, &true_lb, &true_extent);
        if (err != MPI_SUCCESS) {
            throw mpi::experimental::mpi_error(err);
        }

        auto&&      counts = mpi::experimental::counts(buf);
        auto&&      displs = mpi::experimental::displs(buf);
        auto const* count  = std::ranges::data(counts);
        auto const* displ  = std::ranges::data(displs);
        // The arrays may be larger than the communicator; MPI ignores the rest.
        auto const blocks =
            std::min({std::ranges::ssize(counts), std::ranges::ssize(displs), std::ptrdiff_t{num_blocks(comm)}});
        for (std::ptrdiff_t i = 0; i < blocks; ++i) {
            if (count[i] <= 0) {
                continue;
            }
            MPI_Aint const first = offset + static_cast<MPI_Aint>(displ[i]) * extent + true_lb;
            MPI_Aint const last  = first + static_cast<MPI_Aint>(count[i] - 1) * extent;
            // The extent may be negative.
            if (std::min(first, last) < 0 || std::max(first, last) + true_extent > storage_bytes) {
                return false;
            }
        }
    }
    return true;
}

} // namespace kamping::v2::detail
