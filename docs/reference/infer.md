# Inference and deferred buffers

Before each operation, a `kamping::v2` wrapper calls `infer()` with the operation's tag, its buffers and the
communicator. For plain buffers it does nothing. For *deferred* buffers, which do not know their receive count(s)
yet, it obtains them: by probing the message, by a count exchange, or locally where the count is already determined.
See {doc}`../guide/receive-buffers`.

## Deferred buffers

```{doxygenconcept} kamping::v2::deferred_recv_buf
```

```{doxygenconcept} kamping::v2::deferred_recv_buf_v
```

```{doxygenconcept} kamping::v2::deferred_send_buf_v
```

```{doxygenconcept} kamping::v2::has_monotonic_displs
```

```{doxygenoverloads} kamping::v2::materialize
```

```{doxygenvariable} kamping::v2::supports_matched_probe
```

## Count exchange

A variadic receive buffer with deferred counts (`views::auto_counts`, `auto_recv_v<T>()`) gets its counts from the
send counts of all ranks. By default, `infer()` exchanges them with the collective that mirrors the operation
(`MPI_Alltoall` for `alltoallv`, `MPI_Allgather` for `allgatherv`). The receive buffer can choose another strategy with
`views::with_count_exchange`; all ranks must choose the same one. Only the receive buffer chooses: a send buffer that
chooses a count exchange is a compile error. So is a strategy on a gatherv receive buffer: only root has one, so the
other ranks could not follow its choice, and `MPI_Gather` already moves exactly one count per rank.

```{doxygenview} kamping::v2::views::with_count_exchange
```

```{doxygenstruct} kamping::v2::count_exchange::collective
:members:
```

### One-sided count exchange

```{doxygenclass} kamping::v2::count_exchange::one_sided
:members:
```

```{doxygenclass} kamping::v2::count_exchange::one_sided_windows
```

```{doxygenstruct} kamping::v2::count_exchange::one_sided_sync::fence_t
```

```{doxygenstruct} kamping::v2::count_exchange::one_sided_sync::lock_all_t
```

### Writing a strategy

```{doxygenconcept} kamping::v2::count_exchange_for
```

```{doxygenconcept} kamping::v2::chooses_count_exchange
```

```{doxygenoverloads} kamping::v2::count_exchange_of
```

```{doxygenstruct} kamping::v2::count_exchange_traits
```

## Customizing `infer()`

The wrappers call `kamping::v2::infer()`, which selects `infer_traits` by the operation tag and the buffer types.
Specialize it for your own metadata: for buffer types you do not own, for a combination of send and receive buffer,
or, with a constrained partial specialization, for a family of buffers. Call `default_infer()` from a specialization to
keep the default behavior.

`infer()` is not an argument-dependent lookup customization point: overloads of `infer()` in your own namespace, as
earlier versions documented, are no longer called. Move them into a specialization of `infer_traits`.

```{doxygenstruct} kamping::v2::infer_traits
:members:
```

```{doxygenoverloads} kamping::v2::infer
```

The default, one overload per operation:

```{doxygenoverloads} kamping::v2::default_infer
```

## Operation tags

Each operation passes an empty tag type from `kamping::v2::comm_op` as first argument, e.g. `comm_op::allgatherv{}`,
which selects `infer_traits`, the `default_infer()` overload and the overload of a count exchange strategy: `recv`, `mrecv`, `sendrecv`,
`sendrecv_replace`, `bcast`, `gather`, `gatherv`, `scatter`, `scatterv`, `allgather`, `allgatherv`, `alltoall`,
`alltoallv`, `reduce`, `allreduce`, `scan`, `exscan`.
