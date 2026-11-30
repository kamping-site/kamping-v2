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
`views::with_count_exchange`; all ranks must choose the same one.

```{doxygenview} kamping::v2::views::with_count_exchange
```

```{doxygenstruct} kamping::v2::count_exchange::collective
:members:
```

```{doxygenconcept} kamping::v2::count_exchange_for
```

```{doxygenoverloads} kamping::v2::count_exchange_of
```

```{doxygenstruct} kamping::v2::count_exchange_traits
```

## `infer()`

`infer()` is called qualified by the wrappers and is not a customization point; buffers take part through the members
above. One overload per operation:

```{doxygenoverloads} kamping::v2::infer
```

## Operation tags

Each operation passes an empty tag type from `kamping::v2::comm_op` as first argument, e.g. `comm_op::allgatherv{}`,
which selects the `infer()` overload and the overload of a count exchange strategy: `recv`, `mrecv`, `sendrecv`,
`sendrecv_replace`, `bcast`, `gather`, `gatherv`, `scatter`, `scatterv`, `allgather`, `allgatherv`, `alltoall`,
`alltoallv`, `reduce`, `allreduce`, `scan`, `exscan`.
