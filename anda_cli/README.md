# `anda_cli`

Command-line interface for interacting with the Anda engine server.

## Features

- **Agent Execution**: Run AI agents with natural language prompts
- **Cryptographic Utilities**: Generate random bytes for key generation
- **Identity Management**: Ed25519 identities from a PKCS#8 PEM file or a hex secret

## Installation

```sh
git clone https://github.com/ldclabs/anda.git
cd anda
cargo build -p anda_cli
```

## Usage

The CLI defaults to anonymous RPC. For authenticated calls, pass `--id` or set
`ID_SECRET` in the environment or in a local `.env` file (see
[`example.env`](../example.env)). Plain HTTP is enabled for loopback endpoints.
Other HTTP hosts require `--allow-http`.

Use an Ed25519 PKCS#8 PEM file or a 32-byte secret in hex. Run the CLI with
`--id` and no command to print the principal and public key. Secp256k1 PEM files,
such as `dfx` default identities, are not supported.

The CLI signs a bearer CWT for each authenticated request and sets `exp` to 60
seconds after issuance. The server allows five more minutes for clock skew.
The server must trust the CLI public key. Register it only if the key holder
may act as **any** caller.
See the server's [authentication contract](../anda_engine_server/README.md#authentication-contract).

```sh
# Show help
./target/debug/anda_cli --help

# Generate random bytes
./target/debug/anda_cli rand-bytes -l 48 -f hex

# Generate an Ed25519 key pair in hex; the secret key can be used as ID_SECRET
./target/debug/anda_cli rand-bytes --ed25519

# Or create a PEM identity, then show its principal and public key
openssl genpkey -algorithm ed25519 -out my_identity.pem
./target/debug/anda_cli --id my_identity.pem

# Run an agent
./target/debug/anda_cli agent-run --help
./target/debug/anda_cli agent-run -p 'What can you do?'
./target/debug/anda_cli agent-run --id my_identity.pem -p 'What can you do?'
```

## License

Copyright © 2026 [LDC Labs](https://github.com/ldclabs).

`ldclabs/anda` is licensed under the MIT License. See the [MIT license][license] for the full license text.

[license]: ./../LICENSE-MIT
