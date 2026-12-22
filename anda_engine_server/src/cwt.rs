//! Bearer CWT verification.

use cose2::{
    Label, Sign1Message,
    cwt::{Claims, NumericDate},
    iana,
};
use ed25519_dalek::{Signature, VerifyingKey};
use std::cmp::Ordering;

/// Clock skew tolerated on `exp` and `nbf`, in seconds.
const CLOCK_SKEW_SECS: i128 = 5 * 60;

/// Verifies a COSE_Sign1 CWT and returns its claims, or `None` when any check fails.
///
/// The token must be signed with EdDSA or Ed25519 by one of `trusted_keys`, must
/// not carry critical headers this server does not understand, and must be within
/// its validity window.
///
/// A bearer token is not bound to a request body or a target engine, so its only
/// containment is its lifetime. CWT makes `exp` optional, which would allow an
/// unbounded, unrevocable credential; a token without `exp` is therefore rejected.
pub(crate) fn verify_cwt(
    token: &[u8],
    trusted_keys: &[VerifyingKey],
    now_secs: u64,
) -> Option<Claims> {
    let message = Sign1Message::from_slice(token).ok()?;
    message.protected.ensure_crit_understood(&[]).ok()?;
    if !matches!(
        message.protected.alg().ok()?,
        Some(Label::Int(iana::AlgorithmEdDSA | iana::AlgorithmEd25519))
    ) {
        return None;
    }

    let payload = message.payload.as_deref()?;
    let signed = Sign1Message::to_be_signed(message.protected_raw(), &[], payload).ok()?;
    let signature = Signature::from_slice(message.signature()).ok()?;
    if !trusted_keys
        .iter()
        .any(|key| key.verify_strict(&signed, &signature).is_ok())
    {
        return None;
    }

    let claims = Claims::from_slice(payload).ok()?;
    let now = i128::from(now_secs);
    let earliest_exp = NumericDate::Integer(now - CLOCK_SKEW_SECS);
    if claims.expiration?.compare(earliest_exp) != Some(Ordering::Greater) {
        return None;
    }
    let latest_nbf = NumericDate::Integer(now + CLOCK_SKEW_SECS);
    if let Some(nbf) = claims.not_before
        && nbf.compare(latest_nbf) == Some(Ordering::Greater)
    {
        return None;
    }
    Some(claims)
}
