# Security

## Project status

Monolithic is an experimental beta. Its cryptographic primitives and protocol are implemented in this repository and have not received an independent security audit. The built-in tests establish expected behavior for selected cases; they do not establish cryptographic security.

Do not rely on this project for production, commercial, personal-safety, or otherwise sensitive communications. Do not treat the presence of X25519, ML-KEM, authenticated encryption, constant-time helpers, or memory-wiping code as proof that the complete implementation is secure.

## Operational limits

- The implementation is custom code rather than a wrapper around a reviewed cryptographic library.
- Memory locking is best-effort and can be refused by the operating system. Zeroisation cannot guarantee removal of every copy a compiler, operating system, crash dump, or hardware may retain.
- Network exposure, peer-key distribution, endpoint security, and firewall policy remain the operator's responsibility.
- The project is a beta prototype and does not promise a stable protocol or file format.

## Reporting a vulnerability

Please do not publish exploit details, private keys, or sensitive traffic captures in a public issue. If GitHub's private vulnerability reporting feature is available for this repository, use it. Otherwise, contact the maintainer through the [GitHub profile](https://github.com/swe-kristian) and request a private reporting channel before sending technical details.

Include the affected revision, a concise impact statement, and reproducible steps that do not expose real secrets. Allow time for a response and coordinated remediation before public disclosure.