//! OAuth authorization for MCP servers.
//!
//! Configuration types for the Authorization Code (interactive) and Client
//! Credentials (headless) flows, the [`McpCredentialStore`] persistence seam
//! the consuming application implements, and the error classification that
//! tells the session layer an authorization problem from a lifecycle problem.
//! `anda_engine` is a library: it drives the OAuth protocol but never opens a
//! browser, runs a callback server, or decides where tokens live.

use anda_core::{BoxError, Json};
use async_trait::async_trait;
use parking_lot::RwLock;
use rmcp::{
    service::ClientInitializeError,
    transport::{
        AuthError, AuthorizationManager, ClientCredentialsConfig, CredentialStore,
        StoredCredentials,
        auth::{
            AuthorizationCallback, AuthorizationMetadataSource, AuthorizationRequest,
            AuthorizationSession, OAuthClientConfig, OAuthState, WWWAuthenticateParams,
        },
    },
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use super::McpServerConfig;
use super::session::McpTransportConfig;

/// How far ahead of a client-credentials token's expiry to re-establish the session.
///
/// Long-lived tokens reconnect before rmcp's proactive refresh threshold.
pub(crate) const CLIENT_CREDENTIALS_RENEW_BUFFER: Duration = Duration::from_secs(120);

/// Computes the reconnect deadline for a client-credentials token.
///
/// Long-lived tokens renew 120 seconds early. Shorter tokens keep half their useful
/// lifetime, matching rmcp 3.11's capped half-lifetime refresh buffer. A remote
/// authorization server controls `expires_in`, so `checked_add` turns an unrepresentable duration
/// into "no local deadline" instead of panicking the process.
pub(crate) fn client_credentials_deadline(now: Instant, ttl: Duration) -> Option<Instant> {
    let buffer = CLIENT_CREDENTIALS_RENEW_BUFFER.min(ttl / 2);
    now.checked_add(ttl.saturating_sub(buffer))
}

/// OAuth 2.1 authorization for a Streamable HTTP MCP server.
///
/// `anda_engine` is a library: it drives the OAuth *protocol* and exposes the
/// seams, but never opens a browser, runs a callback server, or decides where
/// tokens live. The consuming application owns those concerns (see
/// [`McpToolProvider::begin_authorization`](super::McpToolProvider::begin_authorization) and [`McpCredentialStore`]).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "flow", rename_all = "snake_case")]
pub enum McpOAuthConfig {
    /// Interactive Authorization Code flow with PKCE. Requires a one-time,
    /// out-of-band browser authorization that persists credentials; afterwards
    /// sessions are established from the stored refresh token with no human in
    /// the loop.
    AuthorizationCode(OAuthAuthorizationCodeConfig),
    /// Server-to-server Client Credentials flow (SEP-1046). Fully headless:
    /// tokens are obtained at connection time with no human interaction.
    ClientCredentials(OAuthClientCredentialsConfig),
}

impl McpOAuthConfig {
    pub(crate) fn validate(&self) -> Result<(), BoxError> {
        match self {
            Self::AuthorizationCode(config) => config.validate(),
            Self::ClientCredentials(config) => config.validate(),
        }
    }
}

fn validate_expected_issuer(issuer: Option<&str>) -> Result<(), BoxError> {
    let Some(issuer) = issuer else { return Ok(()) };
    if issuer.trim() != issuer
        || !reqwest::Url::parse(issuer).is_ok_and(|url| {
            matches!(url.scheme(), "http" | "https")
                && url.has_host()
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
        })
    {
        return Err("MCP OAuth expected_issuer must be an HTTP(S) issuer URL without user info, query or fragment".into());
    }
    Ok(())
}

/// Configuration for the interactive OAuth Authorization Code flow.
#[derive(Clone, Default, Deserialize, Serialize)]
pub struct OAuthAuthorizationCodeConfig {
    /// Optional authorization server issuer to require before using credentials.
    /// Supply the issuer identifier exactly as published by the authorization server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_issuer: Option<String>,
    /// Redirect URI registered/used for the authorization request. The consuming
    /// application decides how the redirect is received (loopback, a server
    /// route, or manual paste) and passes the resulting URL back through
    /// [`McpToolProvider::complete_authorization`](super::McpToolProvider::complete_authorization).
    pub redirect_uri: String,
    /// Requested OAuth scopes. When empty, scopes are selected from the server's
    /// `WWW-Authenticate` challenge or protected resource metadata (and
    /// `offline_access` is requested when advertised by the authorization server).
    #[serde(default)]
    pub scopes: Vec<String>,
    /// Client name advertised during dynamic client registration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_name: Option<String>,
    /// Pre-registered `client_id`. Takes priority over CIMD and RFC 7591 dynamic
    /// client registration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,
    /// Optional pre-registered `client_secret` for confidential clients.
    /// Requires [`client_id`](Self::client_id); redacted from [`Debug`] output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
    /// Optional HTTPS URL of a Client ID Metadata Document (SEP-991). Used when
    /// no pre-registered [`client_id`](Self::client_id) is set and the
    /// authorization server advertises `client_id_metadata_document_supported`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_metadata_url: Option<String>,
    /// Optional OIDC Dynamic Client Registration `application_type` (SEP-837),
    /// e.g. `"native"` or `"web"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub application_type: Option<String>,
}

impl std::fmt::Debug for OAuthAuthorizationCodeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthAuthorizationCodeConfig")
            .field("expected_issuer", &self.expected_issuer)
            .field("redirect_uri", &self.redirect_uri)
            .field("scopes", &self.scopes)
            .field("client_name", &self.client_name)
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "[REDACTED]"),
            )
            .field("client_metadata_url", &self.client_metadata_url)
            .field("application_type", &self.application_type)
            .finish()
    }
}

impl OAuthAuthorizationCodeConfig {
    /// Creates an Authorization Code flow configuration for `redirect_uri`.
    pub fn new(redirect_uri: impl Into<String>) -> Self {
        Self {
            redirect_uri: redirect_uri.into(),
            ..Self::default()
        }
    }

    pub(crate) fn validate(&self) -> Result<(), BoxError> {
        validate_expected_issuer(self.expected_issuer.as_deref())?;
        if self.redirect_uri.trim().is_empty() {
            return Err("MCP OAuth authorization_code redirect_uri must not be empty".into());
        }
        if let Some(secret) = &self.client_secret {
            if self
                .client_id
                .as_deref()
                .is_none_or(|id| id.trim().is_empty())
            {
                return Err("MCP OAuth authorization_code client_secret requires client_id".into());
            }
            if secret.trim().is_empty() {
                return Err("MCP OAuth authorization_code client_secret must not be empty".into());
            }
        }
        if let Some(metadata_url) = &self.client_metadata_url {
            let parsed = reqwest::Url::parse(metadata_url).map_err(|err| {
                format!("MCP OAuth authorization_code client_metadata_url is invalid: {err}")
            })?;
            if parsed.scheme() != "https"
                || !parsed.username().is_empty()
                || parsed.password().is_some()
                || parsed.fragment().is_some()
                || parsed.path() == "/"
                || parsed.path().is_empty()
            {
                return Err(
                    "MCP OAuth authorization_code client_metadata_url must be an HTTPS URL \
                     with a non-root path and no user info or fragment"
                        .into(),
                );
            }
        }
        if let Some(application_type) = &self.application_type
            && application_type.trim().is_empty()
        {
            return Err("MCP OAuth authorization_code application_type must not be empty".into());
        }
        Ok(())
    }
}

/// Configuration for the headless OAuth Client Credentials flow.
#[derive(Clone, Deserialize, Serialize)]
pub struct OAuthClientCredentialsConfig {
    /// Optional authorization server issuer to require before using credentials.
    /// Supply the issuer identifier exactly as published by the authorization server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_issuer: Option<String>,
    /// Confidential client id.
    pub client_id: String,
    /// Confidential client secret.
    pub client_secret: String,
    /// Requested OAuth scopes.
    #[serde(default)]
    pub scopes: Vec<String>,
    /// Optional explicit resource indicator (RFC 8707).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<String>,
}

// Custom `Debug` to keep the client secret out of logs and error output, matching
// how `rmcp` redacts its own credential types.
impl std::fmt::Debug for OAuthClientCredentialsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthClientCredentialsConfig")
            .field("expected_issuer", &self.expected_issuer)
            .field("client_id", &self.client_id)
            .field("client_secret", &"[REDACTED]")
            .field("scopes", &self.scopes)
            .field("resource", &self.resource)
            .finish()
    }
}

impl OAuthClientCredentialsConfig {
    pub(crate) fn validate(&self) -> Result<(), BoxError> {
        validate_expected_issuer(self.expected_issuer.as_deref())?;
        if self.client_id.trim().is_empty() {
            return Err("MCP OAuth client_credentials client_id must not be empty".into());
        }
        if self.client_secret.trim().is_empty() {
            return Err("MCP OAuth client_credentials client_secret must not be empty".into());
        }
        Ok(())
    }
}

/// Outcome of [`McpToolProvider::discover_http_oauth`](super::McpToolProvider::discover_http_oauth): the OAuth capabilities
/// an HTTP MCP endpoint advertises.
#[derive(Debug, Clone)]
pub struct McpOAuthMetadata {
    /// Scopes the authorization server advertises (may be empty).
    pub scopes_supported: Vec<String>,
    /// Whether the server supports dynamic client registration (RFC 7591).
    pub registration_supported: bool,
    /// Whether the authorization server advertises Client ID Metadata Document
    /// support (SEP-991 `client_id_metadata_document_supported`).
    pub client_id_metadata_document_supported: bool,
}

/// Pluggable persistence for MCP OAuth credentials, keyed by server id.
/// Preserve the complete [`StoredCredentials`], including `issuer`. The SDK
/// discards tokens whose authorization server cannot be confirmed.
///
/// The library never decides where tokens live; the consuming application
/// supplies an implementation (e.g. backed by an encrypted store) through
/// [`McpToolProviderBuilder::credential_store`](super::McpToolProviderBuilder::credential_store). Refresh tokens are secrets and
/// must be persisted securely.
#[async_trait]
pub trait McpCredentialStore: Send + Sync {
    /// Loads the stored credentials for `server_id`, if any.
    async fn load(&self, server_id: &str) -> Result<Option<StoredCredentials>, BoxError>;
    /// Persists credentials for `server_id`, replacing any previous value.
    async fn save(&self, server_id: &str, credentials: StoredCredentials) -> Result<(), BoxError>;
    /// Removes any stored credentials for `server_id`.
    async fn clear(&self, server_id: &str) -> Result<(), BoxError>;
    /// Optionally handle the authorization server's definitive `invalid_grant`
    /// rejection of a refresh token.
    ///
    /// Called with the credentials used for that refresh attempt while the
    /// refresh guard (if any) is still held. Implementations must not reacquire
    /// that guard or overwrite credentials that have since been replaced.
    async fn on_refresh_token_rejected(
        &self,
        _server_id: &str,
        _credentials: &StoredCredentials,
    ) -> Result<(), BoxError> {
        Ok(())
    }
    /// Optionally lock a complete refresh transaction (load, exchange, save).
    /// Store methods must not reacquire this lock. Shared persistent backends
    /// should coordinate every writer, including sign-out, using the same authority.
    async fn acquire_refresh_guard(
        &self,
        _server_id: &str,
    ) -> Result<Option<rmcp::transport::auth::CredentialRefreshGuard>, BoxError> {
        Ok(None)
    }
}

/// Default in-memory [`McpCredentialStore`]. Credentials do not survive a
/// process restart; supply a persistent implementation in production.
#[derive(Debug, Default)]
pub struct InMemoryMcpCredentialStore {
    credentials: RwLock<HashMap<String, StoredCredentials>>,
    refresh_locks: RwLock<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl InMemoryMcpCredentialStore {
    /// Creates an empty in-memory credential store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl McpCredentialStore for InMemoryMcpCredentialStore {
    async fn acquire_refresh_guard(
        &self,
        server_id: &str,
    ) -> Result<Option<rmcp::transport::auth::CredentialRefreshGuard>, BoxError> {
        let lock = self
            .refresh_locks
            .write()
            .entry(server_id.to_string())
            .or_default()
            .clone();
        Ok(Some(rmcp::transport::auth::CredentialRefreshGuard::new(
            lock.lock_owned().await,
        )))
    }
    async fn load(&self, server_id: &str) -> Result<Option<StoredCredentials>, BoxError> {
        Ok(self.credentials.read().get(server_id).cloned())
    }

    async fn save(&self, server_id: &str, credentials: StoredCredentials) -> Result<(), BoxError> {
        self.credentials
            .write()
            .insert(server_id.to_string(), credentials);
        Ok(())
    }

    async fn clear(&self, server_id: &str) -> Result<(), BoxError> {
        self.credentials.write().remove(server_id);
        Ok(())
    }
}

/// Adapts a keyed [`McpCredentialStore`] to rmcp's per-manager (keyless)
/// `CredentialStore`, bound to a single server id.
pub(crate) struct ScopedCredentialStore {
    pub(crate) server_id: String,
    pub(crate) inner: Arc<dyn McpCredentialStore>,
}

#[async_trait]
impl CredentialStore for ScopedCredentialStore {
    async fn acquire_refresh_guard(
        &self,
    ) -> Result<Option<rmcp::transport::auth::CredentialRefreshGuard>, AuthError> {
        self.inner
            .acquire_refresh_guard(&self.server_id)
            .await
            .map_err(|err| AuthError::CredentialStoreError(err.to_string()))
    }
    async fn load(&self) -> Result<Option<StoredCredentials>, AuthError> {
        self.inner
            .load(&self.server_id)
            .await
            .map_err(|err| AuthError::CredentialStoreError(err.to_string()))
    }

    async fn save(&self, credentials: StoredCredentials) -> Result<(), AuthError> {
        self.inner
            .save(&self.server_id, credentials)
            .await
            .map_err(|err| AuthError::CredentialStoreError(err.to_string()))
    }

    async fn clear(&self) -> Result<(), AuthError> {
        self.inner
            .clear(&self.server_id)
            .await
            .map_err(|err| AuthError::CredentialStoreError(err.to_string()))
    }

    async fn on_refresh_token_rejected(
        &self,
        credentials: &StoredCredentials,
    ) -> Result<(), AuthError> {
        self.inner
            .on_refresh_token_rejected(&self.server_id, credentials)
            .await
            .map_err(|err| AuthError::CredentialStoreError(err.to_string()))
    }
}

/// Error returned when establishing a session for a server configured with the
/// OAuth Authorization Code flow, but no usable stored credentials exist yet.
///
/// The consuming application should catch this (via [`BoxError`] downcast) and
/// run [`McpToolProvider::begin_authorization`](super::McpToolProvider::begin_authorization) /
/// [`McpToolProvider::complete_authorization`](super::McpToolProvider::complete_authorization) before retrying.
#[derive(Debug, Clone)]
pub struct McpAuthorizationRequired {
    /// The MCP server id that needs interactive authorization.
    pub server_id: String,
}

impl std::fmt::Display for McpAuthorizationRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MCP server {} requires interactive OAuth authorization; \
             call begin_authorization/complete_authorization first",
            self.server_id
        )
    }
}

impl std::error::Error for McpAuthorizationRequired {}

/// Whether a failed connection attempt was about credentials rather than the
/// lifecycle, in which case retrying with a different opener cannot help.
pub(crate) fn is_authorization_error(err: &(dyn std::error::Error + 'static)) -> bool {
    use rmcp::transport::streamable_http_client::StreamableHttpError;
    if let Some(service_err) = err.downcast_ref::<rmcp::service::ServiceError>() {
        if service_err.is_authorization_required() {
            return true;
        }
        if let rmcp::service::ServiceError::TransportSend(transport) = service_err {
            return is_authorization_error(transport.error.as_ref());
        }
    }
    if let Some(error) = err.downcast_ref::<ClientInitializeError>() {
        if error.is_authorization_required() {
            return true;
        }
        match error {
            ClientInitializeError::TransportError { error, .. } => {
                return is_authorization_error(error.error.as_ref());
            }
            ClientInitializeError::LegacyFallbackFailed { fallback, .. } => {
                return is_authorization_error(fallback.as_ref());
            }
            _ => {}
        }
    }
    if let Some(error) = err.downcast_ref::<StreamableHttpError<super::http_client::HttpError>>() {
        return matches!(
            error,
            StreamableHttpError::AuthRequired(_)
                | StreamableHttpError::InsufficientScope(_)
                | StreamableHttpError::Client(super::http_client::HttpError::Status(401 | 403))
                | StreamableHttpError::Auth(
                    AuthError::AuthorizationRequired | AuthError::TokenRefreshRejected(_)
                )
        );
    }
    if err.is::<McpAuthorizationRequired>() {
        return true;
    }
    // Credential acquisition reports a revoked or unusable grant directly, before
    // any transport exists; the handshake reports it wrapped in a transport error.
    matches!(
        err.downcast_ref::<AuthError>(),
        Some(AuthError::AuthorizationRequired | AuthError::TokenRefreshRejected(_))
    )
}

/// Extracts the `WWW-Authenticate` header from a 401 or 403 transport/service
/// error so interactive OAuth can proceed reactively or step up scopes.
pub(crate) fn extract_auth_challenge(err: &(dyn std::error::Error + 'static)) -> Option<String> {
    use rmcp::transport::streamable_http_client::{
        AuthRequiredError, InsufficientScopeError, StreamableHttpError,
    };
    if let Some(service_err) = err.downcast_ref::<rmcp::service::ServiceError>() {
        if let Some(challenge) = service_err.auth_challenge() {
            return Some(challenge.to_string());
        }
        if let rmcp::service::ServiceError::TransportSend(transport) = service_err {
            return extract_auth_challenge(transport.error.as_ref());
        }
    }
    if let Some(init_err) = err.downcast_ref::<ClientInitializeError>() {
        if let Some(challenge) = init_err.auth_challenge() {
            return Some(challenge.to_string());
        }
        match init_err {
            ClientInitializeError::TransportError { error, .. } => {
                return extract_auth_challenge(error.error.as_ref());
            }
            ClientInitializeError::LegacyFallbackFailed { fallback, .. } => {
                return extract_auth_challenge(fallback.as_ref());
            }
            _ => {}
        }
    }
    if let Some(http_err) = err.downcast_ref::<StreamableHttpError<super::http_client::HttpError>>()
        && let Some(challenge) = http_err.auth_challenge()
    {
        return Some(challenge.to_string());
    }
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(current) = source {
        if let Some(auth_required) = current.downcast_ref::<AuthRequiredError>() {
            return Some(auth_required.www_authenticate_header.clone());
        }
        if let Some(insufficient_scope) = current.downcast_ref::<InsufficientScopeError>() {
            return Some(insufficient_scope.www_authenticate_header.clone());
        }
        source = current.source();
    }
    None
}

/// Extracts the `scope` parameter from a 403 `InsufficientScope` error, if present.
pub(crate) fn extract_required_scope(err: &(dyn std::error::Error + 'static)) -> Option<String> {
    use rmcp::transport::streamable_http_client::{InsufficientScopeError, StreamableHttpError};
    if let Some(rmcp::service::ServiceError::TransportSend(transport)) =
        err.downcast_ref::<rmcp::service::ServiceError>()
    {
        return extract_required_scope(transport.error.as_ref());
    }
    if let Some(init_err) = err.downcast_ref::<ClientInitializeError>() {
        match init_err {
            ClientInitializeError::TransportError { error, .. } => {
                return extract_required_scope(error.error.as_ref());
            }
            ClientInitializeError::LegacyFallbackFailed { fallback, .. } => {
                return extract_required_scope(fallback.as_ref());
            }
            _ => {}
        }
    }
    if let Some(StreamableHttpError::InsufficientScope(scope_err)) =
        err.downcast_ref::<StreamableHttpError<super::http_client::HttpError>>()
    {
        return scope_err.required_scope.clone();
    }
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(current) = source {
        if let Some(scope_err) = current.downcast_ref::<InsufficientScopeError>() {
            return scope_err.required_scope.clone();
        }
        source = current.source();
    }
    None
}

/// Re-labels a credential failure on an interactive server as
/// [`McpAuthorizationRequired`], the signal applications are told to act on.
///
/// [`authorize_from_store`] raises that error when nothing is stored, but a grant
/// the authorization server has since revoked only shows up later, as a rejected
/// refresh or a `401` during the handshake. Both mean the same thing to the
/// caller — run the interactive flow again — so both are reported the same way.
/// The underlying cause is logged rather than dropped silently.
///
/// [`authorize_from_store`]: McpToolProvider::authorize_from_store
pub(crate) fn authorization_required_hint(config: &McpServerConfig, err: BoxError) -> BoxError {
    if err.is::<McpAuthorizationRequired>() || !is_authorization_error(err.as_ref()) {
        return err;
    }
    let McpTransportConfig::StreamableHttp(http) = &config.transport else {
        return err;
    };
    if !matches!(&http.auth, Some(McpOAuthConfig::AuthorizationCode(_))) {
        return err;
    }

    log::warn!(
        "MCP server {}: stored authorization is no longer usable ({err}); interactive \
         authorization must run again",
        config.id
    );
    McpAuthorizationRequired {
        server_id: config.id.clone(),
    }
    .into()
}

/// Probes an HTTP MCP endpoint to determine whether it requires OAuth.
///
/// Performs RFC 9728 protected-resource / RFC 8414 authorization-server
/// discovery against `url`. Returns `None` when the endpoint advertises no
/// OAuth support (it uses a static bearer token or no auth), or `Some` with
/// the discovered metadata otherwise.
pub(crate) async fn discover_http_oauth(url: &str) -> Result<Option<McpOAuthMetadata>, BoxError> {
    let manager = AuthorizationManager::new(url).await?;
    let resolution = manager.resolve_metadata().await?;
    if resolution.source == AuthorizationMetadataSource::LegacyEndpointFallback {
        return Ok(None);
    }
    let metadata = resolution.metadata;
    let client_id_metadata_document_supported = metadata
        .additional_fields
        .get("client_id_metadata_document_supported")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    Ok(Some(McpOAuthMetadata {
        scopes_supported: metadata.scopes_supported.unwrap_or_default(),
        registration_supported: metadata.registration_endpoint.is_some(),
        client_id_metadata_document_supported,
    }))
}

fn merge_unique_scopes(groups: impl IntoIterator<Item = Vec<String>>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut merged = Vec::new();
    for group in groups {
        for scope in group {
            if !scope.is_empty() && seen.insert(scope.clone()) {
                merged.push(scope);
            }
        }
    }
    merged
}

// Configure the issuer before either discovery or restoration can set metadata.
async fn authorization_code_manager(
    url: &str,
    ac: &OAuthAuthorizationCodeConfig,
    store: ScopedCredentialStore,
) -> Result<AuthorizationManager, AuthError> {
    let mut manager = AuthorizationManager::new(url).await?;
    if let Some(issuer) = &ac.expected_issuer {
        manager.set_expected_issuer(issuer)?;
    }
    manager.set_credential_store(store);
    Ok(manager)
}

/// Builds the manager for one interactive Authorization Code flow and returns
/// it with the authorization URL to open in a browser.
///
/// Resolves the server's OAuth metadata (seeded from `challenge` when present),
/// then follows MCP's registration priority via [`AuthorizationSession::new`]:
/// pre-registered client credentials, Client ID Metadata Documents (SEP-991),
/// and finally dynamic client registration (RFC 7591). On `insufficient_scope`
/// challenges (SEP-2350), retain scopes granted by this authorization server.
/// The returned manager holds the PKCE/CSRF state consumed by
/// [`complete_authorization_exchange`].
pub(crate) async fn begin_authorization_manager(
    url: &str,
    ac: &OAuthAuthorizationCodeConfig,
    store: ScopedCredentialStore,
    challenge: Option<&str>,
) -> Result<(AuthorizationManager, String), BoxError> {
    let prior_grant = store
        .load()
        .await?
        .map(|stored| (stored.issuer, stored.granted_scopes));
    let mut manager = authorization_code_manager(url, ac, store).await?;
    let metadata = manager
        .resolve_metadata_from_challenge(challenge)
        .await?
        .metadata;
    // Mirror rmcp's StoredCredentials::recorded_for, including grants
    // recorded against a token endpoint when the issuer was unavailable.
    let prior_scopes = match prior_grant {
        Some((Some(recorded), scopes))
            if metadata.issuer.as_deref() == Some(recorded.as_str())
                || recorded == metadata.token_endpoint =>
        {
            scopes
        }
        _ => Vec::new(),
    };
    manager.set_metadata(metadata);

    let mut request = AuthorizationRequest::new(ac.redirect_uri.clone())
        .with_client_name(ac.client_name.as_deref().unwrap_or("Anda Engine MCP Host"));
    if let Some(client_id) = &ac.client_id {
        request = request.with_preregistered_client(client_id.clone());
        if let Some(client_secret) = &ac.client_secret {
            request = request.with_client_secret(client_secret.clone());
        }
    }
    if let Some(client_metadata_url) = &ac.client_metadata_url {
        request = request.with_client_metadata_url(client_metadata_url.clone());
    }
    if let Some(application_type) = &ac.application_type {
        request = request.with_application_type(application_type.clone());
    }

    let challenge_params = challenge.and_then(|header| {
        reqwest::Url::parse(url)
            .ok()
            .map(|base_url| WWWAuthenticateParams::parse(header, &base_url))
    });
    let is_step_up = challenge_params
        .as_ref()
        .is_some_and(WWWAuthenticateParams::is_insufficient_scope);
    let challenged_scopes: Vec<String> = challenge_params
        .as_ref()
        .and_then(|params| params.scope.as_deref())
        .map(|scope| scope.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();

    if is_step_up {
        let merged = merge_unique_scopes([prior_scopes, ac.scopes.clone(), challenged_scopes]);
        if !merged.is_empty() {
            request = request.with_scopes(merged);
        }
    } else if !ac.scopes.is_empty() {
        request = request.with_scopes(ac.scopes.clone());
    } else {
        request = request.with_initial_scope_selection();
    }

    let session = AuthorizationSession::new(manager, request)
        .await
        .map_err(|(_, err)| BoxError::from(err))?;
    Ok((session.auth_manager, session.auth_url))
}

/// Completes the Authorization Code exchange using the full redirect URL the
/// authorization server sent back (carrying `code`, `state`, and optionally
/// RFC 9207 `iss`). On success the credentials are persisted through the
/// manager's credential store.
pub(crate) async fn complete_authorization_exchange(
    manager: AuthorizationManager,
    redirect_url: &str,
) -> Result<(), BoxError> {
    let callback = AuthorizationCallback::from_redirect_url(redirect_url)?;
    manager
        .exchange_code_for_token_with_issuer(
            &callback.code,
            &callback.csrf_token,
            callback.issuer.as_deref(),
        )
        .await?;
    Ok(())
}

/// Rebuilds an authorized manager from persisted Authorization Code
/// credentials, refreshing on demand. Errors with [`McpAuthorizationRequired`]
/// when no usable credentials exist yet, so the caller can trigger the
/// interactive flow.
pub(crate) async fn authorize_from_store(
    server_id: &str,
    url: &str,
    ac: &OAuthAuthorizationCodeConfig,
    store: ScopedCredentialStore,
    challenge: Option<&str>,
) -> Result<AuthorizationManager, BoxError> {
    let mut manager = authorization_code_manager(url, ac, store).await?;
    if challenge.is_some() {
        let resolution = manager.resolve_metadata_from_challenge(challenge).await?;
        manager.set_metadata(resolution.metadata);
    }
    if !manager.initialize_from_store().await? {
        return Err(McpAuthorizationRequired {
            server_id: server_id.to_string(),
        }
        .into());
    }
    // `StoredCredentials` does not persist confidential client secrets; reapply
    // the configured secret so token refreshes authenticate properly.
    if let Some(client_secret) = &ac.client_secret {
        let client_id = match &ac.client_id {
            Some(client_id) => client_id.clone(),
            None => manager.get_credentials().await?.0,
        };
        let mut cfg = OAuthClientConfig::new(client_id, ac.redirect_uri.clone())
            .with_client_secret(client_secret.clone());
        if let Some(application_type) = &ac.application_type {
            cfg = cfg.with_application_type(application_type.clone());
        }
        manager.configure_client(cfg)?;
    }
    Ok(manager)
}

/// Obtains an authorized manager via the headless Client Credentials flow and
/// reports when the token expires.
///
/// RFC 6749 §4.4.3 says a client-credentials grant SHOULD NOT issue a refresh token, and
/// rmcp's only renewal path is `refresh_token`. Once the access token expires, every
/// request fails with `AuthorizationRequired` and nothing re-runs this exchange. The
/// returned deadline lets the session expire itself slightly early so the caller
/// reconnects and mints a fresh token instead of failing permanently.
pub(crate) async fn authorize_client_credentials(
    url: &str,
    config: &OAuthClientCredentialsConfig,
) -> Result<(AuthorizationManager, Option<Instant>), BoxError> {
    let mut state = OAuthState::new(url, None).await?;
    if let Some(issuer) = &config.expected_issuer {
        state.set_expected_issuer(issuer)?;
    }
    state
        .authenticate_client_credentials(ClientCredentialsConfig::ClientSecret {
            client_id: config.client_id.clone(),
            client_secret: config.client_secret.clone(),
            scopes: config.scopes.clone(),
            resource: config.resource.clone(),
        })
        .await?;

    // Renew before rmcp's proactive refresh would require a new grant. `expires_in` is
    // read through the token response's `Serialize` impl so this does not depend on
    // `oauth2` directly, which would risk a version skew with the one rmcp uses.
    let expires_at = match state.get_credentials().await {
        Ok((_, Some(token))) => serde_json::to_value(&token)
            .ok()
            .and_then(|token| token.get("expires_in").and_then(Json::as_u64))
            .and_then(|secs| {
                client_credentials_deadline(Instant::now(), Duration::from_secs(secs))
            }),
        _ => None,
    };

    let manager = state
        .into_authorization_manager()
        .ok_or("MCP client_credentials authorization did not complete")?;
    Ok((manager, expires_at))
}
