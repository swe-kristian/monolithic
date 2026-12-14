# Contributing

Contributions that improve correctness, clarity, test coverage, portability, or documentation are welcome. The project is experimental, so avoid presenting changes as security guarantees.

## Before opening a pull request

1. Open an issue for substantial behavior changes or new protocol features.
2. Keep changes focused and explain the reasoning in the pull request.
3. Add or update tests for changed behavior.
4. Run `cargo test --release` and `cargo check --release` locally.
5. Never include private keys, secrets, real traffic captures, or generated build output.

## Cryptography-related changes

Describe the applicable standards, test vectors, assumptions, and compatibility impact. A passing test suite does not replace independent review. Avoid adding a new algorithm or protocol claim without clear references and test coverage.

By submitting a contribution, you agree that it may be distributed under the repository's MIT License. Contributions remain subject to the same experimental security status as the rest of the project.