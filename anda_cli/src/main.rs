//! Command-line client for interacting with Anda engine servers.
//!
//! The binary can generate random material, make anonymous or authenticated RPC calls, run
//! agents, and call tools against an `anda_engine_server` endpoint.

use anda_core::{
    AgentInput, AgentOutput, BoxError, RPCRequestRef, ToolInput, ToolOutput, cbor_rpc,
    check_http_url,
};
use base64::{Engine, prelude::BASE64_URL_SAFE};
use cbor2::{Value, from_slice, to_canonical_vec};
use clap::{Parser, Subcommand};
use ed25519_dalek::SigningKey;
use rand::Rng;
use reqwest::header;
use serde::{Serialize, de::DeserializeOwned};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

mod identity;

use identity::Identity;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Cli {
    /// Ed25519 identity: a PKCS#8 PEM file path or a 32-byte secret in hex.
    ///
    /// Requests are authenticated with a short-lived token signed by this key, so
    /// the server must trust its public key.
    #[arg(
        long,
        global = true,
        env = "ID_SECRET",
        hide_env_values = true,
        default_value = "Anonymous"
    )]
    id: String,

    /// Allow plain `http://` endpoints on non-loopback hosts.
    ///
    /// Plain HTTP exposes the payload and any bearer token to the network.
    /// Loopback endpoints are allowed by default for local development.
    #[arg(long, global = true)]
    allow_http: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

impl Cli {
    fn rpc_client(&self, endpoint: &str) -> Result<RpcClient, BoxError> {
        let identity = Identity::load(&self.id)?;
        let client = RpcClient::new(identity, allow_http_for(endpoint, self.allow_http))?;
        println!("principal: {}", client.identity.principal());
        Ok(client)
    }
}

/// CBOR RPC client that authenticates with the caller's identity.
struct RpcClient {
    http: reqwest::Client,
    identity: Identity,
    allow_http: bool,
}

impl RpcClient {
    fn new(identity: Identity, allow_http: bool) -> Result<Self, BoxError> {
        let http = reqwest::Client::builder()
            .use_rustls_tls()
            .https_only(!allow_http)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(120))
            .gzip(true)
            .user_agent(concat!(
                env!("CARGO_PKG_NAME"),
                "/",
                env!("CARGO_PKG_VERSION")
            ))
            .build()?;
        Ok(Self {
            http,
            identity,
            allow_http,
        })
    }

    async fn rpc<T: DeserializeOwned>(
        &self,
        endpoint: &str,
        method: &str,
        args: &impl Serialize,
    ) -> Result<T, BoxError> {
        let url = check_http_url(endpoint, self.allow_http)?;
        let body = to_canonical_vec(&RPCRequestRef {
            method,
            params: &to_canonical_vec(args)?.into(),
        })?;

        let mut headers = header::HeaderMap::new();
        let now_secs = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        if let Some(token) = self.identity.bearer_token(now_secs)? {
            let mut value = header::HeaderValue::try_from(format!("Bearer {token}"))?;
            value.set_sensitive(true);
            headers.insert(header::AUTHORIZATION, value);
        }

        let res = cbor_rpc(&self.http, url.as_str(), method, Some(headers), body).await?;
        Ok(from_slice(&res)?)
    }
}

/// Whether the client may use plain HTTP for `endpoint`.
///
/// Defaults to loopback-only: the built-in endpoint default is `http://127.0.0.1:8042`, so
/// local use needs no flag, while a remote `http://` target requires opting in explicitly
/// rather than silently transmitting a bearer token in the clear.
fn allow_http_for(endpoint: &str, forced: bool) -> bool {
    if forced {
        return true;
    }

    let Ok(url) = url::Url::parse(endpoint) else {
        return false;
    };
    url.scheme() == "http"
        && match url.host() {
            Some(url::Host::Domain("localhost")) => true,
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            _ => false,
        }
}

/// CLI subcommands supported by `anda`.
#[derive(Subcommand)]
pub enum Commands {
    /// Generate random bytes with the given length and format
    RandBytes {
        /// Number of bytes to generate, capped at 1024.
        #[arg(short, long, default_value = "32")]
        len: usize,
        /// Output format: hex or base64, default is hex
        #[arg(short, long, default_value = "hex")]
        format: String,

        /// Whether to generate an ed25519 key pair, if true, the len will be ignored.
        #[arg(long)]
        ed25519: bool,
    },

    /// Call an RPC method with CBOR-encoded arguments.
    /// Example: `anda_cli rpc --id ./identity.pem -m information`
    Rpc {
        /// RPC endpoint URL.
        #[arg(short, long, default_value = "http://127.0.0.1:8042/default")]
        endpoint: String,

        /// RPC method name
        #[arg(short, long)]
        method: String,

        /// RPC arguments in JSON string, default is [], means no arguments.
        #[arg(short, long, default_value = "[]")]
        data: String,
    },

    /// Run an AI agent with the given prompt and name on the endpoint.
    AgentRun {
        /// Engine endpoint URL.
        #[arg(short, long, default_value = "http://127.0.0.1:8042/default")]
        endpoint: String,

        /// Prompt to send to the agent.
        #[arg(short, long)]
        prompt: String,

        /// Optional agent name. Empty means the server default.
        #[arg(short, long)]
        name: Option<String>,
    },

    /// Call a tool with the given name and args on the endpoint.
    ToolCall {
        /// Engine endpoint URL.
        #[arg(short, long, default_value = "http://127.0.0.1:8042/default")]
        endpoint: String,

        /// Tool name to call.
        #[arg(short, long)]
        name: String,

        /// Tool arguments as a JSON string.
        #[arg(short, long)]
        args: String,
    },
}

fn normalize_rpc_data(data: &str) -> Result<serde_json::Value, serde_json::Error> {
    let args: serde_json::Value = serde_json::from_str(data)?;
    Ok(if args.is_array() {
        args
    } else {
        serde_json::json!(vec![args])
    })
}

fn agent_input(name: &Option<String>, prompt: &str) -> AgentInput {
    AgentInput {
        name: name.clone().unwrap_or_default(),
        prompt: prompt.to_string(),
        ..Default::default()
    }
}

fn tool_input(name: &str, args: &str) -> Result<ToolInput<serde_json::Value>, serde_json::Error> {
    Ok(ToolInput {
        name: name.to_string(),
        args: serde_json::from_str(args)?,
        ..Default::default()
    })
}

fn bounded_rand_len(len: usize) -> usize {
    len.min(1024)
}

fn format_bytes(bytes: &[u8], format: &str) -> String {
    match format {
        "hex" => hex::encode(bytes),
        "base64" => BASE64_URL_SAFE.encode(bytes),
        _ => format!("{bytes:?}"),
    }
}

fn format_ed25519_key_pair(bytes: [u8; 32], format: &str) -> (String, String) {
    let signing_key = SigningKey::from_bytes(&bytes);
    let verifying_key = signing_key.verifying_key();
    match format {
        "hex" => (hex::encode(bytes), hex::encode(verifying_key.to_bytes())),
        _ => (
            BASE64_URL_SAFE.encode(bytes),
            BASE64_URL_SAFE.encode(verifying_key.to_bytes()),
        ),
    }
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
    dotenv::dotenv().ok();
    let cli = Cli::parse();
    match &cli.command {
        Some(Commands::RandBytes {
            len,
            format,
            ed25519,
        }) => {
            let mut rng = rand::rng();

            if *ed25519 {
                let mut bytes = [0u8; 32];
                rng.fill_bytes(&mut bytes);
                let (secret_key, public_key) = format_ed25519_key_pair(bytes, format);
                println!("Secret Key: {secret_key}");
                println!("Public Key: {public_key}");
            } else {
                let mut bytes = vec![0u8; bounded_rand_len(*len)];
                rng.fill_bytes(&mut bytes);
                println!("{}", format_bytes(&bytes, format));
            }
        }

        Some(Commands::Rpc {
            endpoint,
            method,
            data,
        }) => {
            let client = cli.rpc_client(endpoint)?;
            let args = normalize_rpc_data(data)?;

            let res: Value = client.rpc(endpoint, method, &args).await?;
            println!("{:?}", res);
        }

        Some(Commands::AgentRun {
            endpoint,
            name,
            prompt,
        }) => {
            let client = cli.rpc_client(endpoint)?;

            let res: AgentOutput = client
                .rpc(endpoint, "agent_run", &(&agent_input(name, prompt),))
                .await?;
            println!("{:?}", res);
        }

        Some(Commands::ToolCall {
            endpoint,
            name,
            args,
        }) => {
            let client = cli.rpc_client(endpoint)?;
            let input = tool_input(name, args)?;

            let res: ToolOutput<serde_json::Value> =
                client.rpc(endpoint, "tool_call", &(&input,)).await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }

        None => {
            let identity = Identity::load(&cli.id)?;
            println!("principal: {}", identity.principal());
            if let Some(public_key) = identity.public_key() {
                println!("public key: {}", hex::encode(public_key.to_bytes()));
            }
            println!("no command");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_parses_defaults_and_all_subcommands() {
        Cli::command().debug_assert();

        let cli = Cli::parse_from(["anda"]);
        assert_eq!(cli.id, "Anonymous");
        assert!(cli.command.is_none());

        let cli = Cli::parse_from(["anda", "rand-bytes", "--len", "8", "--format", "base64"]);
        match cli.command.unwrap() {
            Commands::RandBytes {
                len,
                format,
                ed25519,
            } => {
                assert_eq!(len, 8);
                assert_eq!(format, "base64");
                assert!(!ed25519);
            }
            _ => panic!("expected rand-bytes"),
        }

        let cli = Cli::parse_from([
            "anda",
            "--id",
            "Anonymous",
            "rpc",
            "--endpoint",
            "http://127.0.0.1:8042/default",
            "--method",
            "status",
            "--data",
            "{\"ok\":true}",
        ]);
        match cli.command.unwrap() {
            Commands::Rpc {
                endpoint,
                method,
                data,
            } => {
                assert!(endpoint.ends_with("/default"));
                assert_eq!(method, "status");
                assert_eq!(data, "{\"ok\":true}");
            }
            _ => panic!("expected rpc"),
        }

        let cli = Cli::parse_from(["anda", "agent-run", "-p", "hello", "-n", "writer"]);
        match cli.command.unwrap() {
            Commands::AgentRun {
                endpoint,
                prompt,
                name,
            } => {
                assert!(endpoint.contains("127.0.0.1"));
                assert_eq!(prompt, "hello");
                assert_eq!(name.as_deref(), Some("writer"));
            }
            _ => panic!("expected agent-run"),
        }

        let cli = Cli::parse_from([
            "anda",
            "tool-call",
            "-n",
            "lookup",
            "-a",
            "{\"q\":\"anda\"}",
        ]);
        match cli.command.unwrap() {
            Commands::ToolCall {
                endpoint,
                name,
                args,
            } => {
                assert!(endpoint.contains("127.0.0.1"));
                assert_eq!(name, "lookup");
                assert_eq!(args, "{\"q\":\"anda\"}");
            }
            _ => panic!("expected tool-call"),
        }
    }

    #[test]
    fn pure_command_helpers_prepare_outputs_and_inputs() {
        assert_eq!(bounded_rand_len(8), 8);
        assert_eq!(bounded_rand_len(2048), 1024);
        assert_eq!(format_bytes(&[0, 15, 255], "hex"), "000fff");
        assert_eq!(format_bytes(&[1, 2, 3], "base64"), "AQID");
        assert_eq!(format_bytes(&[1, 2], "debug"), "[1, 2]");

        let (secret_hex, public_hex) = format_ed25519_key_pair([7_u8; 32], "hex");
        assert_eq!(secret_hex.len(), 64);
        assert_eq!(public_hex.len(), 64);
        let (secret_b64, public_b64) = format_ed25519_key_pair([7_u8; 32], "base64");
        assert!(!secret_b64.is_empty());
        assert!(!public_b64.is_empty());
        assert_ne!(secret_hex, secret_b64);

        assert_eq!(
            normalize_rpc_data("[1,2]").unwrap(),
            serde_json::json!([1, 2])
        );
        assert_eq!(
            normalize_rpc_data("{\"ok\":true}").unwrap(),
            serde_json::json!([{"ok": true}])
        );
        assert!(normalize_rpc_data("not json").is_err());

        let input = agent_input(&Some("writer".to_string()), "draft");
        assert_eq!(input.name, "writer");
        assert_eq!(input.prompt, "draft");
        let input = agent_input(&None, "draft");
        assert_eq!(input.name, "");

        let input = tool_input("lookup", "{\"q\":\"anda\"}").unwrap();
        assert_eq!(input.name, "lookup");
        assert_eq!(input.args["q"], "anda");
        assert!(tool_input("lookup", "bad json").is_err());
    }

    #[test]
    fn plain_http_is_allowed_only_for_loopback_or_an_explicit_opt_in() {
        // Requests carry a token signed by the user's identity, so plain HTTP to a remote
        // host exposes a replayable credential. Local development still works unflagged
        // because the built-in endpoint defaults are loopback.
        for endpoint in [
            "http://127.0.0.1:8042/default",
            "HTTP://localhost:8042/default",
            "http://localhost:8042/default",
            "http://LOCALHOST:8042/default",
            "http://[::1]:8042/default",
            "http://[0:0:0:0:0:0:0:1]:8042/default",
            "http://127.0.0.1",
        ] {
            assert!(
                allow_http_for(endpoint, false),
                "{endpoint} is loopback and must be allowed"
            );
        }

        for endpoint in [
            "http://engine.example/default",
            "http://169.254.169.254/latest",
            // Userinfo must not be mistaken for the host.
            "http://127.0.0.1@evil.example/default",
            "not-a-url",
        ] {
            assert!(
                !allow_http_for(endpoint, false),
                "{endpoint} is not loopback and must require --allow-http"
            );
            assert!(
                allow_http_for(endpoint, true),
                "{endpoint} must be allowed once --allow-http is passed"
            );
        }

        // https endpoints never need the plain-http allowance.
        assert!(!allow_http_for("https://engine.example/default", false));
    }
}
