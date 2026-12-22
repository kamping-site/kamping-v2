// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

#pragma once

/// @file
/// Named regions around the stages of an operation, for profiling tools.
///
/// KaMPIng-v2 reports its regions to the functions in `kamping::v2::instrumentation::active_hooks`. It does not depend
/// on a tool: install the functions of the one you use, e.g. for Caliper
///
///     kamping::v2::instrumentation::active_hooks = {cali_begin_region, cali_end_region};
///
/// The regions are:
/// - `kamping.<operation>`: a whole operation, e.g. `kamping.alltoallv`. For a non-blocking one (`kamping.isend`),
///   this is the call that starts it, not its completion. Wrappers that only issue one MPI call without a buffer
///   (barriers, probes, waiting) have no region.
/// - `kamping.infer`: the transfer of metadata before the operation (see infer.hpp), and inside it
///   `kamping.probe` (probing for a message to size the receive buffer) and `kamping.count_exchange` (the count
///   exchange strategy of alltoallv and allgatherv).
/// - `kamping.flatten`, `kamping.displs` and `kamping.resize`: copying a nested send buffer into a flat one
///   (`views::flatten_v`), computing displacements, and resizing a receive buffer. They happen on first access, usually
///   while the arguments of the MPI call are evaluated. If the counts are exchanged, that already reads the send
///   counts, so `kamping.flatten` is then inside `kamping.count_exchange`.
///
/// Libraries built on KaMPIng-v2 can report regions of their own with `KAMPING_V2_REGION`, as dstl does (`dstl.*`).
///
/// Disabled by default. Unless `KAMPING_V2_ENABLE_INSTRUMENTATION` is defined (by the CMake option of the same name),
/// the regions compile to nothing and `active_hooks` does not exist, so installing hooks that would never be called
/// is a compile error. All translation units of a program must agree on the setting.

#ifdef KAMPING_V2_ENABLE_INSTRUMENTATION

namespace kamping::v2::instrumentation {

/// A function called with the name of a region.
using hook = void (*)(char const* name);

/// The functions called when a region begins and ends. A null pointer is not called.
///
/// Regions of one thread are properly nested, also when an operation throws. The names have static storage duration.
/// The functions may be called from several threads at once; `end` must not throw.
struct hooks {
    hook begin = nullptr; ///< Called when a region begins.
    hook end   = nullptr; ///< Called when a region ends.
};

    // One set of hooks per program, also if shared libraries are built with hidden visibility.
    #if defined(__GNUC__)
        #pragma GCC visibility push(default)
    #endif

/// The hooks in use; none by default. Assign `{}` to remove them. Must not be changed while another thread is inside a
/// KaMPIng-v2 call.
inline hooks active_hooks{};

    #if defined(__GNUC__)
        #pragma GCC visibility pop
    #endif

/// Reports a region to the active hooks from construction to destruction. Use `KAMPING_V2_REGION` instead, which
/// compiles to nothing if the instrumentation is disabled.
class region {
    char const* _name;
    // Kept from the beginning of the region, so that a region is ended by the hooks that began it.
    hook _end;

public:
    /// Begins the region `name`, which must outlive it.
    explicit region(char const* name) : _name(name), _end(active_hooks.end) {
        if (active_hooks.begin != nullptr) {
            active_hooks.begin(name);
        }
    }

    /// Ends the region.
    ~region() {
        if (_end != nullptr) {
            _end(_name);
        }
    }

    region(region const&)            = delete;
    region& operator=(region const&) = delete;
};

} // namespace kamping::v2::instrumentation

    // The line number makes the variable unique, so that nested regions in one function do not shadow each other.
    #define KAMPING_V2_REGION_CONCAT_IMPL(a, b) a##b
    #define KAMPING_V2_REGION_CONCAT(a, b)      KAMPING_V2_REGION_CONCAT_IMPL(a, b)

    /// Marks the rest of the enclosing scope as the region `name`, a string with static storage duration.
    #define KAMPING_V2_REGION(name)                                                                           \
        ::kamping::v2::instrumentation::region const KAMPING_V2_REGION_CONCAT(kamping_v2_region_, __LINE__) { \
            name                                                                                              \
        }
#else
    #define KAMPING_V2_REGION(name) static_cast<void>(0)
#endif
