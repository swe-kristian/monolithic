# Monolithic

[![CI](https://github.com/swe-kristian/monolithic/actions/workflows/ci.yml/badge.svg)](https://github.com/swe-kristian/monolithic/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust edition](https://img.shields.io/badge/Rust-2021-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2021/)

**A zero-third-party-dependency Rust prototype for hybrid post-quantum encrypted UDP messaging and TCP tunneling.** It combines an experimental cryptographic implementation with a small command-line runtime and an embedded self-test suite.

> **Status: beta / experimental.** This project has not received an independent cryptographic or security audit. Do not use it to protect real-world, sensitive, or production traffic. See [Security](SECURITY.md) before running it.

## What it contains

- Hybrid key establishment combining X25519 and ML-KEM.
- In-tree implementations of SHA-3/SHAKE, ChaCha20-Poly1305, and the key-exchange primitives.
- UDP-based encrypted chat and a multiplexed TCP-over-UDP tunnel.
- Replay checks, retransmission and re-key paths, plus a command-line known-answer/self-test suite.
- Best-effort secret-buffer zeroisation and operating-system memory locking.
- No third-party Rust crates; the code uses Rust's standard library and operating-system APIs.

The repository keeps the implementation in one source file to make the module boundaries and prototype easy to inspect. The module map is in [Architecture](docs/architecture.md).

## Build and test

Install a current stable Rust toolchain, then run:

```sh
cargo build --release
cargo test --release
```

The project also supports compiling the source directly:

```sh
rustc --edition 2021 -C opt-level=3 monolithic.rs -o monolithic
rustc --edition 2021 --test -C opt-level=3 monolithic.rs -o monolithic_test
./monolithic_test
```

The test suite currently contains 90 tests. It exercises primitive test vectors, protocol handling, replay rejection, packet parsing, CLI validation, and UDP integration paths. Passing tests are not a security audit.

## Quick start

Generate identities for both peers. Keep each `.key` file private and exchange the matching `.pub` files through a trusted channel.

```sh
./target/release/monolithic keygen --out alice
./target/release/monolithic keygen --out bob
```

Start the server using Bob's private key and Alice's public key:

```sh
./target/release/monolithic chat-server \
  --listen 127.0.0.1:9000 \
  --key bob.key \
  --peer-pub alice.pub
```

In another terminal, start the client using Alice's private key and Bob's public key:

```sh
./target/release/monolithic chat-client \
  --connect 127.0.0.1:9000 \
  --key alice.key \
  --peer-pub bob.pub
```

Type a line in either terminal to send a message. The loopback example is for local experimentation; configure network exposure and firewall rules deliberately. The full command reference, including tunnel examples and optional re-key/chaff settings, is in [Usage](docs/usage.md).

## Repository layout

```text
.
├── monolithic.rs            # Single-file implementation and tests
├── Cargo.toml               # Dependency-free Cargo build metadata
├── docs/
│   ├── architecture.md      # Module map and data flow
│   └── usage.md             # CLI reference and examples
├── .github/workflows/ci.yml # Build and test automation
├── CONTRIBUTING.md
├── SECURITY.md
└── LICENSE
```

## Design notes

The implementation is organized as private modules in one file: constant-time helpers, secret memory and randomness, SHA-3/SHAKE, authenticated encryption, X25519, ML-KEM, the handshake/session protocol, wire framing, and the CLI runtime. Keeping these pieces together is a deliberate prototype trade-off, not a claim that the code is ready for deployment.

See [Architecture](docs/architecture.md) for the module map and [Security](SECURITY.md) for the project's limits and reporting guidance.

## License

MIT. See [LICENSE](LICENSE).