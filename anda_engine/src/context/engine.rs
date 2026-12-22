//! Public engine card.
//!
//! [`EngineCard`] is the public description an engine returns from
//! [`Engine::information`](crate::engine::Engine::information): its identity,
//! metadata ([`AgentInfo`]), and exported agent and tool definitions.

use anda_core::{Function, Principal};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Maximum length in bytes of any URL in agent information.
const MAX_URL_BYTES: usize = 2048;

/// Information about the engine, including agent and tool definitions.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EngineCard {
    /// The principal ID of the engine.
    pub id: Principal,
    /// Information about the agent, including name, description, and supported protocols.
    pub info: AgentInfo,
    /// Definitions for agents in the engine.
    pub agents: Vec<Function>,
    /// Definitions for tools in the engine.
    pub tools: Vec<Function>,
}

/// Contains descriptive and operational information about an AI agent.
///
/// This structure holds the metadata and configuration details that define
/// an agent's capabilities, endpoints, and supported protocols.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct AgentInfo {
    /// Unique account identifier of the agent.
    pub handle: String,

    /// Human readable name of the agent.
    /// (e.g. "Anda")
    pub name: String,

    /// A URL to an image representing the agent, such as a logo or avatar.
    /// (e.g. "https://DOMAIN/path/to/image.png")
    pub image: String,

    /// A human-readable description of the agent. Used to assist users and
    /// other agents in understanding what the agent can do.
    /// (e.g. "Agent that helps users with recipes and cooking.")
    pub description: String,

    /// An endpoint URL for the agent. This is the URL that other agents and
    /// users will use to communicate with the agent.
    pub endpoint: String,

    /// Communication protocols the agent supports.
    pub protocols: Vec<AgentProtocol>,

    /// Information about the agent's service provider.
    pub provider: Option<AgentProvider>,
}

impl AgentInfo {
    /// Validates the agent information to ensure it meets system requirements.
    ///
    /// Checks for:
    /// - Handle format
    /// - Name presence and format
    /// - Description length
    /// - Image and endpoint URL validity
    /// - Protocol count and configuration validity
    /// - Provider validity
    ///
    /// # Returns
    /// - `Ok(())` if validation passes
    /// - `Err(String)` with a descriptive error message if validation fails
    pub fn validate(&self) -> Result<(), String> {
        validate_handle(&self.handle)?;

        if self.name.is_empty() {
            return Err("name is required".to_string());
        }

        if self.name.trim() != self.name {
            return Err("name cannot contain leading or trailing whitespace".to_string());
        }

        if self.name.len() > 32 {
            return Err("name cannot be longer than 32 bytes".to_string());
        }

        if self.description.len() > 512 {
            return Err("description cannot be longer than 512 bytes".to_string());
        }

        if !self.image.is_empty() {
            check_https_url("image", &self.image)?;
        }

        check_https_url("endpoint", &self.endpoint)?;

        if self.protocols.len() > 16 {
            return Err("cannot declare more than 16 protocols".to_string());
        }

        let mut names = HashSet::with_capacity(self.protocols.len());
        for protocol in &self.protocols {
            protocol.validate()?;
            if !names.insert(protocol.name.as_str()) {
                return Err(format!("duplicate protocol name: {}", protocol.name));
            }
        }

        if let Some(provider) = &self.provider {
            provider.validate()?;
        }

        Ok(())
    }
}

/// Information about the agent's communication protocol.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AgentProtocol {
    /// The name of the agent protocol. Should be uppercase.
    /// (e.g. "A2A", "MCP", "X402")
    pub name: String,
    /// A URI for the agent protocol's endpoint.
    /// (e.g. "https://DOMAIN/.well-known/agent.json")
    pub endpoint: String,
    /// The version of the agent protocol.
    /// (e.g. "v1")
    pub version: Option<String>,
}

impl AgentProtocol {
    /// Validates the agent protocol information to ensure it meets system requirements.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("protocol name is required".to_string());
        }

        if !self
            .name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        {
            return Err("protocol name must be uppercase letters, digits, '_' or '-'".to_string());
        }

        if self.name.len() > 12 {
            return Err("protocol name cannot be longer than 12 bytes".to_string());
        }

        if self.endpoint.is_empty() {
            return Err("protocol endpoint is required".to_string());
        }

        // HTTP endpoints must be https URLs; other URIs are accepted as they are.
        if self
            .endpoint
            .get(..4)
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("http"))
        {
            check_https_url("protocol endpoint", &self.endpoint)?;
        } else if self.endpoint.len() > MAX_URL_BYTES {
            return Err(format!(
                "protocol endpoint cannot be longer than {MAX_URL_BYTES} bytes"
            ));
        }

        if self.version.as_ref().is_some_and(|v| v.len() > 32) {
            return Err("protocol version cannot be longer than 32 bytes".to_string());
        }

        Ok(())
    }
}

/// Information about the agent's service provider.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AgentProvider {
    /// The unique identifier of the agent provider.
    pub id: Principal,
    /// The name of the agent provider's organization.
    pub name: String,
    /// The agent provider's logo.
    pub logo: String,
    /// A URL for the agent provider's website or relevant documentation.
    pub url: String,
}

impl AgentProvider {
    /// Validates the agent provider information to ensure it meets system requirements.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("provider name is required".to_string());
        }

        if self.name.trim() != self.name {
            return Err("provider name cannot contain leading or trailing whitespace".to_string());
        }

        if self.name.len() > 32 {
            return Err("provider name cannot be longer than 32 bytes".to_string());
        }

        check_https_url("provider logo", &self.logo)?;
        check_https_url("provider url", &self.url)?;

        Ok(())
    }
}

/// Validates an agent handle to ensure it doesn't contain invalid characters.
///
/// # Rules
/// - Must not be empty
/// - Must not exceed 64 characters
/// - Must start with a lowercase letter
/// - Can only contain: lowercase letters (a-z), digits (0-9), and underscores (_)
fn validate_handle(handle: &str) -> Result<(), String> {
    if handle.is_empty() {
        return Err("handle is required".into());
    }

    if handle.len() > 64 {
        return Err("handle cannot be longer than 64 bytes".into());
    }

    let mut iter = handle.chars();
    if !matches!(iter.next(), Some('a'..='z')) {
        return Err("handle must start with a lowercase letter".into());
    }

    for c in iter {
        if !matches!(c, 'a'..='z' | '0'..='9' | '_' ) {
            return Err(format!("handle contains invalid character: {c:?}"));
        }
    }
    Ok(())
}

/// Checks that `value` is a valid https URL of at most [`MAX_URL_BYTES`] bytes.
/// `field` names the value in the error message.
fn check_https_url(field: &str, value: &str) -> Result<(), String> {
    if value.len() > MAX_URL_BYTES {
        return Err(format!(
            "{field} cannot be longer than {MAX_URL_BYTES} bytes"
        ));
    }

    let url = url::Url::parse(value).map_err(|_| format!("{field} is not a valid URL"))?;
    if url.scheme() != "https" {
        return Err(format!("{field} should start with https://"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_protocol_validate_rejects_lowercase_name() {
        let protocol = AgentProtocol {
            name: "mcp".into(),
            endpoint: "https://agent.example/protocol".into(),
            version: Some("v1".into()),
        };

        assert!(matches!(protocol.validate(), Err(message) if message.contains("uppercase")));
    }

    #[test]
    fn agent_info_validate_accepts_valid_configuration() {
        let info = sample_agent_info();

        assert!(info.validate().is_ok());
    }

    #[test]
    fn agent_info_validate_detects_duplicate_protocol_names() {
        let mut info = sample_agent_info();
        info.protocols.push(AgentProtocol {
            name: "MCP".into(),
            endpoint: "https://agent.example/dup".into(),
            version: Some("v1".into()),
        });

        assert!(
            matches!(info.validate(), Err(message) if message.contains("duplicate protocol name"))
        );
    }

    #[test]
    fn agent_provider_validate_rejects_insecure_logo_url() {
        let provider = AgentProvider {
            id: sample_principal(3),
            name: "Anda Labs".into(),
            logo: "http://example.com/logo.png".into(),
            url: "https://example.com".into(),
        };

        assert!(
            matches!(provider.validate(), Err(message) if message.contains("should start with https"))
        );
    }

    #[test]
    fn validate_handle_enforces_rules() {
        assert!(validate_handle("agent_1").is_ok());
        assert!(validate_handle("").is_err());
        assert!(validate_handle("1agent").is_err());
        assert!(validate_handle("agent-1").is_err());
    }

    #[test]
    fn agent_info_validate_bounds_urls_and_protocols() {
        let mut info = sample_agent_info();
        info.image = String::new();
        assert!(info.validate().is_ok());

        info.image = "http://agent.example/image.png".into();
        assert!(matches!(info.validate(), Err(message) if message.starts_with("image")));

        let mut info = sample_agent_info();
        info.endpoint = format!("https://agent.example/{}", "a".repeat(MAX_URL_BYTES));
        assert!(matches!(info.validate(), Err(message) if message.contains("cannot be longer")));

        let mut info = sample_agent_info();
        info.protocols = (0..17)
            .map(|i| AgentProtocol {
                name: format!("P{i}"),
                endpoint: "https://agent.example/protocol".into(),
                version: None,
            })
            .collect();
        assert!(matches!(info.validate(), Err(message) if message.contains("more than 16")));
    }

    #[test]
    fn agent_protocol_validate_checks_name_endpoint_and_version() {
        let protocol = |name: &str, endpoint: &str, version: Option<&str>| AgentProtocol {
            name: name.into(),
            endpoint: endpoint.into(),
            version: version.map(Into::into),
        };

        assert!(
            protocol("X402", "https://agent.example/x402", Some("v2"))
                .validate()
                .is_ok()
        );
        // Non-HTTP URIs are accepted as they are.
        assert!(protocol("ANDA", "urn:anda:agent", None).validate().is_ok());

        assert!(
            protocol("M CP", "https://agent.example", None)
                .validate()
                .is_err()
        );
        assert!(
            protocol("MCP", "HTTP://agent.example", None)
                .validate()
                .is_err()
        );
        assert!(
            protocol("MCP", "https://agent.example", Some(&"v".repeat(33)))
                .validate()
                .is_err()
        );
    }

    fn sample_principal(seed: u8) -> Principal {
        Principal::self_authenticating([seed; 32])
    }

    fn sample_agent_info() -> AgentInfo {
        AgentInfo {
            handle: "agent_one".into(),
            name: "Agent One".into(),
            image: "https://agent.example/image.png".into(),
            description: "Helpful agent".into(),
            endpoint: "https://agent.example/api".into(),
            protocols: vec![AgentProtocol {
                name: "MCP".into(),
                endpoint: "https://agent.example/protocol".into(),
                version: Some("v1".into()),
            }],
            provider: Some(AgentProvider {
                id: sample_principal(2),
                name: "Anda Labs".into(),
                logo: "https://example.com/logo.png".into(),
                url: "https://example.com".into(),
            }),
        }
    }

    #[test]
    fn agent_info_reads_records_written_with_a_handle_canister() {
        let info = sample_agent_info();
        let mut json = serde_json::to_value(&info).unwrap();
        assert!(json.get("handle_canister").is_none());

        // Cards from engines before 0.22 always carry the field.
        for value in [serde_json::Value::Null, "aaaaa-aa".into()] {
            json["handle_canister"] = value;
            let parsed: AgentInfo = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(parsed.handle, info.handle);
        }
    }
}
