# Usage

Build the binary and run the embedded tests:

```sh
cargo build --release
cargo test --release
```

The executable is at `target/release/monolithic`. For a direct `rustc` build, see [Building and testing](#building-and-testing).

## Generate peer identities

Each participant needs a private identity file and a public identity file. Create one pair per participant:

```sh
monolithic keygen --out alice
monolithic keygen --out bob
```

This creates `alice.key` and `alice.pub`, then `bob.key` and `bob.pub`. On Unix, private key files are created with mode `0600`. Share public keys through an authenticated channel. Never commit private keys or paste them into issue reports.

## Start an encrypted chat

Run the server with its own private key and the client's public key:

```sh
monolithic chat-server \
  --listen 127.0.0.1:9000 \
  --key bob.key \
  --peer-pub alice.pub
```

Run the client with its own private key and the server's public key:

```sh
monolithic chat-client \
  --connect 127.0.0.1:9000 \
  --key alice.key \
  --peer-pub bob.pub
```

For remote peers, replace the loopback address with the intended server address and configure routing and firewall rules. Use the loopback configuration first when exploring the prototype.

## Forward TCP connections through the tunnel

Tunnel mode carries TCP streams through a UDP session. The server listens for the encrypted UDP session and forwards accepted tunnel streams to the configured TCP service:

```sh
monolithic tunnel-server \
  --listen 0.0.0.0:9000 \
  --forward 127.0.0.1:8080 \
  --key bob.key \
  --peer-pub alice.pub
```

The client exposes a local TCP listener. Applications connect to that listener, and their streams are carried to the server's forwarding destination:

```sh
monolithic tunnel-client \
  --connect 127.0.0.1:9000 \
  --bind 127.0.0.1:8081 \
  --key alice.key \
  --peer-pub bob.pub
```

In this example, connect a local application to `127.0.0.1:8081` to reach the TCP service configured on the server. Do not expose local or remote listeners beyond the intended network without understanding the consequences.

## Optional session settings

Chat and tunnel commands accept these optional flags:

| Flag | Default | Meaning |
|---|---:|---|
| `--rekey-packets <n>` | `10000` | Packet-count threshold used by the session re-key policy. |
| `--rekey-secs <seconds>` | `120` | Time threshold used by the session re-key policy. |
| `--chaff-ms <milliseconds>` | `0` | Chat-only interval for sending cover-traffic frames; zero disables chaff. Maximum accepted interval: `3600000` ms. |

The code prints accepted command forms with:

```sh
monolithic help
```

## Run the cryptographic self-test command

```sh
monolithic selftest
```

The self-test command runs the in-tree known-answer checks. The unit test suite also covers parsing, packet rejection, replay handling, session negotiation, and UDP exchanges. Neither is a substitute for independent security review.

## Building and testing

Cargo commands:

```sh
cargo build --release
cargo test --release
```

Direct `rustc` commands, which need no Cargo metadata:

```sh
rustc --edition 2021 -C opt-level=3 monolithic.rs -o monolithic
rustc --edition 2021 --test -C opt-level=3 monolithic.rs -o monolithic_test
./monolithic_test
```

No third-party Rust crates are used.