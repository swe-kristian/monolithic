# Architecture

Monolithic is a single-file Rust prototype. Its implementation is divided into private modules so the cryptographic primitives, session protocol, wire format, and command-line runtime remain separately inspectable.

## Module map

| Module | Responsibility |
|---|---|
| `ct` | Mask-based comparison and selection helpers. |
| `mem` | Random-byte access, secret containers, best-effort page locking, and buffer wiping. |
| `keccak` | Keccak-f[1600], SHA3-256/512, SHAKE128/256, and a SHAKE-based KDF. |
| `aead` | ChaCha20, Poly1305, and authenticated-encryption operations. |
| `x25519` | X25519 key agreement. |
| `mlkem` | ML-KEM key generation, encapsulation, and decapsulation. |
| `protocol` | Peer identities, hybrid handshake, key derivation, session state, and re-key messages. |
| `wire` | Fixed-size encrypted packet framing and authenticated header handling. |
| `runtime` | Key generation, chat, TCP tunneling, self-tests, and benchmarks. |
| `tests` | Cross-module checks, including cryptographic vectors and local UDP flows. |

The source begins with constant-time helpers and memory utilities. Higher-level protocol and runtime modules use these lower-level components directly through the crate's private module tree.

## Message path

```mermaid
flowchart LR
    A[Chat input or TCP stream] --> B[Session protocol]
    B --> C[Hybrid handshake and session keys]
    C --> D[Wire framing]
    D --> E[UDP socket]
    E --> F[Peer packet validation]
    F --> G[Authenticated decryption]
    G --> H[Chat output or forwarded TCP stream]
```

The handshake authenticates peers against configured public-key files. Session traffic is carried in UDP datagrams. Chat sends individual lines. Tunnel mode multiplexes reliable TCP byte streams over the encrypted datagram session, with bounded buffering and retransmission logic in the runtime.

This diagram describes the intended software flow, not a security proof. See [SECURITY.md](../SECURITY.md) for known limits.

## Build shape

`Cargo.toml` points the `monolithic` binary target directly at `monolithic.rs`. Cargo is used for reproducible build and test commands, but the project has no third-party crate dependencies. The source can also be compiled directly with `rustc`; see [Usage](usage.md#building-and-testing).