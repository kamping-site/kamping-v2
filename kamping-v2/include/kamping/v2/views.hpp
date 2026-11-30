// Copyright (c) 2026 Karlsruhe Institute of Technology
// SPDX-License-Identifier: BSL-1.0

/// @file
/// Includes all view adaptors (`kamping::v2::views::`) and the receive buffer factories built from them.

#pragma once

#include "kamping/v2/views/adaptor.hpp"                  // IWYU pragma: export
#include "kamping/v2/views/all.hpp"                      // IWYU pragma: export
#include "kamping/v2/views/auto_counts_view.hpp"         // IWYU pragma: export
#include "kamping/v2/views/auto_displs_view.hpp"         // IWYU pragma: export
#include "kamping/v2/views/auto_recv.hpp"                // IWYU pragma: export
#include "kamping/v2/views/auto_recv_v.hpp"              // IWYU pragma: export
#include "kamping/v2/views/chunked_view.hpp"             // IWYU pragma: export
#include "kamping/v2/views/concepts.hpp"                 // IWYU pragma: export
#include "kamping/v2/views/flatten_v_view.hpp"           // IWYU pragma: export
#include "kamping/v2/views/payload.hpp"                  // IWYU pragma: export
#include "kamping/v2/views/ref_single_view.hpp"          // IWYU pragma: export
#include "kamping/v2/views/resize_v_view.hpp"            // IWYU pragma: export
#include "kamping/v2/views/resize_view.hpp"              // IWYU pragma: export
#include "kamping/v2/views/with_count_exchange_view.hpp" // IWYU pragma: export
#include "kamping/v2/views/with_count_view.hpp"          // IWYU pragma: export
#include "kamping/v2/views/with_counts_view.hpp"         // IWYU pragma: export
#include "kamping/v2/views/with_displs_view.hpp"         // IWYU pragma: export
#include "kamping/v2/views/with_type_view.hpp"           // IWYU pragma: export
#include "kamping/v2/views/with_value_type_view.hpp"     // IWYU pragma: export
