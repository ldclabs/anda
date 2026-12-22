//! Caller identity for engine server requests.

use anda_core::{BoxError, Principal};
use base64::{Engine, prelude::BASE64_URL_SAFE_NO_PAD};
use cose2::{Sign1Message, cwt::Claims, iana};
use ed25519_dalek::{Signer, SigningKey, VerifyingKey, pkcs8::DecodePrivateKey};

/// Lifetime of the token attached to each request, in seconds.
///
/// A token is not bound to the request it is sent with, so it stays only long
/// enough to reach the server. The server checks it once, on arrival; a
/// long-running call does not need a longer one.
const TOKEN_LIFETIME_SECS: u64 = 60;

/// DER prefix of an Ed25519 `SubjectPublicKeyInfo` (RFC 8410), followed by the raw key.
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];

/// The anonymous caller, or one that signs with an Ed25519 key.
#[derive(Debug)]
pub enum Identity {
    Anonymous,
    Ed25519(Box<SigningKey>),
}

impl Identity {
    /// Loads `Anonymous`, an Ed25519 PKCS#8 PEM file, or a 32-byte secret in hex.
    ///
    /// Errors never echo the input, which may be a mistyped secret. A path is only
    /// reported once it is known to be an existing file.
    pub fn load(secret_or_path: &str) -> Result<Self, BoxError> {
        if secret_or_path == "Anonymous" {
            return Ok(Self::Anonymous);
        }

        // Report the real PEM error for an existing file instead of retrying as hex.
        if std::path::Path::new(secret_or_path).is_file() {
            let pem = std::fs::read_to_string(secret_or_path)?;
            return SigningKey::from_pkcs8_pem(&pem)
                .map(|key| Self::Ed25519(Box::new(key)))
                .map_err(|err| {
                    format!(
                        "failed to parse {secret_or_path:?} as an Ed25519 PKCS#8 PEM key: {err}"
                    )
                    .into()
                });
        }

        let secret = hex::decode(secret_or_path)
            .map_err(|_| "invalid identity: expected a PEM file path or a 32-byte hex secret")?;
        let secret: [u8; 32] = secret.try_into().map_err(|secret: Vec<u8>| {
            format!(
                "invalid identity length: expected 32 bytes, got {}",
                secret.len()
            )
        })?;
        Ok(Self::Ed25519(Box::new(SigningKey::from_bytes(&secret))))
    }

    /// Returns the caller principal.
    pub fn principal(&self) -> Principal {
        match self {
            Self::Anonymous => Principal::anonymous(),
            Self::Ed25519(key) => {
                let public_key = key.verifying_key();
                let der = [&ED25519_SPKI_PREFIX[..], public_key.as_bytes()].concat();
                Principal::self_authenticating(der)
            }
        }
    }

    /// Returns the public key a server must trust to accept this identity.
    pub fn public_key(&self) -> Option<VerifyingKey> {
        match self {
            Self::Anonymous => None,
            Self::Ed25519(key) => Some(key.verifying_key()),
        }
    }

    /// Signs a short-lived bearer CWT, or returns `None` for the anonymous caller.
    pub fn bearer_token(&self, now_secs: u64) -> Result<Option<String>, BoxError> {
        let Self::Ed25519(key) = self else {
            return Ok(None);
        };
        let claims = Claims {
            subject: Some(self.principal().to_text()),
            issued_at: Some(now_secs.into()),
            expiration: Some((now_secs + TOKEN_LIFETIME_SECS).into()),
            ..Default::default()
        };
        let mut message = Sign1Message::new(Some(claims.to_vec()?));
        let signed = message.prepare_signature(Some(iana::AlgorithmEdDSA.into()), None, None)?;
        message.set_signature(key.sign(&signed).to_bytes().to_vec())?;
        // HTTP Bearer tokens cannot include ByteBufB64's "b64:" display prefix.
        Ok(Some(BASE64_URL_SAFE_NO_PAD.encode(message.to_vec()?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET_HEX: &str = "0707070707070707070707070707070707070707070707070707070707070707";
    /// Principal of `SECRET_HEX`, as computed by `ic-agent` in anda_cli 0.17.
    const PRINCIPAL: &str = "tek7g-2zmny-nzjwg-ansf7-rkxv6-z32x6-3flbb-ous5d-pygjx-wkhlc-jae";
    /// `SECRET_HEX` as PKCS#8 v1, the encoding written by `openssl genpkey`.
    const PEM: &str = "-----BEGIN PRIVATE KEY-----\nMC4CAQAwBQYDK2VwBCIEIAcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcH\n-----END PRIVATE KEY-----\n";

    fn load_file(name: &str, content: &str) -> Result<Identity, BoxError> {
        let path = std::env::temp_dir().join(format!("anda_cli_{}_{name}", std::process::id()));
        std::fs::write(&path, content).unwrap();
        let identity = Identity::load(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        identity
    }

    #[test]
    fn hex_and_pem_identities_keep_their_principal() {
        assert_eq!(
            Identity::load(SECRET_HEX).unwrap().principal().to_text(),
            PRINCIPAL
        );
        assert_eq!(
            load_file("valid.pem", PEM).unwrap().principal().to_text(),
            PRINCIPAL
        );

        let anonymous = Identity::load("Anonymous").unwrap();
        assert_eq!(anonymous.principal(), Principal::anonymous());
        assert!(anonymous.public_key().is_none());
        assert!(anonymous.bearer_token(0).unwrap().is_none());
    }

    #[test]
    fn invalid_identities_are_reported_without_the_secret() {
        for secret in ["not-hex-secret", "0707", &format!("{SECRET_HEX}07")] {
            let err = Identity::load(secret).unwrap_err().to_string();
            assert!(err.starts_with("invalid identity"), "{err}");
            assert!(!err.contains(secret), "{err}");
        }

        // Secp256k1 keys were supported by the removed ICP client.
        let ec = "-----BEGIN EC PRIVATE KEY-----\nMHQCAQEEIA==\n-----END EC PRIVATE KEY-----\n";
        let err = load_file("ec.pem", ec).unwrap_err().to_string();
        assert!(err.contains("Ed25519 PKCS#8 PEM"), "{err}");
        assert!(!err.contains("MHQCAQEEIA"), "{err}");
    }

    #[test]
    fn bearer_token_is_short_lived_and_names_the_caller() {
        let identity = Identity::load(SECRET_HEX).unwrap();
        let token = identity.bearer_token(1_000).unwrap().unwrap();
        let token = BASE64_URL_SAFE_NO_PAD.decode(token).unwrap();
        let message = Sign1Message::from_slice(&token).unwrap();
        let payload = message.payload.as_deref().unwrap();

        let signed = Sign1Message::to_be_signed(message.protected_raw(), &[], payload).unwrap();
        let signature = ed25519_dalek::Signature::from_slice(message.signature()).unwrap();
        identity
            .public_key()
            .unwrap()
            .verify_strict(&signed, &signature)
            .unwrap();

        let claims = Claims::from_slice(payload).unwrap();
        assert_eq!(claims.subject.as_deref(), Some(PRINCIPAL));
        assert_eq!(claims.issued_at, Some(1_000_u64.into()));
        assert_eq!(claims.expiration, Some(1_060_u64.into()));
    }
}
