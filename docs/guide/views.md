# Views

The C++20 ranges library introduced *range adaptors*: lazy, composable transformations written with a pipe.
`std::views::take(n)` does not copy or modify anything; it produces a lightweight view of the first `n` elements of
a range. KaMPIng-v2 applies the same idea to MPI buffers. Its views attach or override MPI properties — the
datatype, the element count, per-rank counts and displacements — and compose with each other and with the standard
views:

```cpp
v2::send(data | std::views::take(n), dest, comm);                 // standard view
v2::send(data | views::with_type(my_type), dest, comm);           // override the datatype
v2::send(data | std::views::take(n) | views::with_type(my_type),  // both
         dest, comm);
```

Every view produces a buffer again, so it works with every operation. All views live in `kamping::v2::views`; the
{doc}`reference <../reference/views>` lists them.

## How views work

A view wraps a buffer and forwards all accessors to it, except those it is responsible for:
`views::with_type(dt)` returns `dt` from `type()` and passes `ptr()` and `count()` through unchanged. Views that
compute something do so lazily, when an operation first asks for it, and only once: `views::auto_displs` computes
the displacements as the exclusive prefix sum of the counts. Composing views therefore allocates and computes
nothing, and costs nothing if their result is never used.

## Ownership

Like the standard views, a view borrows an lvalue and owns an rvalue:

```cpp
std::vector<int> v = ...;
auto a = v | views::with_type(dt);                 // refers to v
auto b = std::move(v) | views::with_type(dt);      // owns the vector
```

This carries through to the results of operations: buffers that were moved in are handed back by value, borrowed
buffers by reference (see {doc}`nonblocking`).

## Attaching per-rank counts and displacements

For variable-size collectives, `with_counts` and `with_displs` attach existing counts and displacements, and
`auto_displs` computes the displacements from the counts:

```cpp
// counts and displacements you already have
auto a = data | views::with_counts(counts) | views::with_displs(displs);
// displacements computed from the counts
auto b = data | views::with_counts(counts) | views::auto_displs;
```

If the displacements you provide are monotonically non-decreasing, say so with
`views::with_displs(monotonic, displs)`: a receive buffer can then be sized from the last count and displacement
alone.

With assertions enabled, the variable-size collectives check that the counts and displacements stay within the
container, taking the datatype into account. This is only possible for containers such as `std::vector`: a
`std::span` may be part of a larger array.

`views::flatten_v()` builds a variable-size send buffer from a range of per-rank ranges, and `views::chunked` splits
a variable-size buffer back into per-rank `std::span`s:

```cpp
std::vector<std::vector<int>> per_rank = ...;   // per_rank[i] goes to rank i
auto [_, recv] = v2::alltoallv(per_rank | views::flatten_v(),
                               v2::auto_recv_v<int>(), comm);
for (auto from_rank : recv | views::chunked) { ... }  // std::spans
```

## Single values

`views::ref_single(x)` makes a single value a buffer of one element:

```cpp
int sum = local;
v2::allreduce(v2::inplace, views::ref_single(sum), comm);
```

## Advanced: named views

The rest of this page only matters if you give a view a name and use it more than once. Pipelines written in the call
need none of it, and views are cheap enough to make a new one for every call.

### Reusing a view

Like the standard views, a view refers to your data and follows its changes. Some views also store something, as
`std::views::filter` stores where its first element is. After changing what that came from, make a new view:

| View | Stores | Make a new view after changing |
|---|---|---|
| `with_count(n)` | `n` | the number of elements |
| `auto_displs` | the displacements | the counts |
| `resize` | the count of the last receive | the size of the container |
| `serialize`, `kokkos` | a copy of the data to send | the content |

Receiving through a view updates what it stores. `resize` is meant for one receive, like `std::back_inserter` for one
algorithm:

```cpp
auto view = buf | views::resize;
v2::recv(view, source, comm);           // receives 3 elements
buf.assign(5, 0);
v2::send(view, dest, comm);             // wrong: the count is still 3
v2::send(buf, dest, comm);              // sends 5 elements
```

Sending fewer elements than the container holds is valid in MPI, so neither MPI nor KaMPIng-v2 reports such an old
count.

A named view is useful to send the same data several times. This serializes `object` once:

```cpp
auto message = object | views::serialize;
for (int dest: neighbors) {
    v2::send(message, dest, comm);
}
```

### Avoiding allocations in a loop

A new view per call does not have to allocate: `auto_displs` can store the displacements in a container of yours.

```cpp
std::vector<int> displs;
for (...) {
    // ... change data and counts ...
    v2::alltoallv(data | views::with_counts(counts) | views::auto_displs(v2::resize, displs), recv, comm);
}
```

### Extending a named view

A view is itself copied into the next one, or moved if it is a temporary. A named view that owns its data (or
counts, displacements, ...) cannot be copied, so say whether to borrow it or to hand it over:

```cpp
auto buf = std::vector<int>{} | views::resize;     // owns the vector
v2::recv(buf, source, comm);                       // passing it directly borrows it, as usual

auto c = buf | views::with_type(dt);               // does not compile
auto d = v2::ref_view(buf) | views::with_type(dt); // refers to buf
auto e = std::move(buf) | views::with_type(dt);    // takes over the vector
```

This is the rule of the standard library, where `std::ranges::ref_view` does the same.

### Sharing a view between threads

`auto_displs`, `flatten_v`, `serialize` and `kokkos` compute on first use, even if the view is `const`. Do not let
several threads use such a view for the first time at once. Call `v2::materialize(buf)` before starting the threads;
afterwards, using the view only reads it.
