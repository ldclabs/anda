use ic_auth_types::{ByteArrayB64, ByteBufB64};
use ic_principal::Principal;
use jiff::{Timestamp, tz::Offset};
use serde::Serialize;
use sha3::{Digest, Sha3_256};

use anda_db_schema::{Json, Map};

pub use anda_db_schema::Resource;

/// Borrowed view of a [`Resource`] suitable for serialization.
#[derive(Debug, Serialize)]
pub struct ResourceRef<'a> {
    /// The unique identifier for this resource in the Anda DB collection.
    pub _id: u64,

    /// A list of tags that identifies the type of this resource.
    /// "text", "image", "audio", "video", etc.
    pub tags: &'a [String],

    /// A human-readable name for this resource.
    pub name: &'a String,

    /// A description of what this resource represents.
    /// This can be used by clients to improve the LLM's understanding of available resources.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<&'a String>,

    /// The URI of this resource.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uri: Option<&'a String>,

    /// MIME type. See <https://developer.mozilla.org/en-US/docs/Web/HTTP/MIME_types/Common_types>.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<&'a String>,

    /// The binary data of this resource.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blob: Option<&'a ByteBufB64>,

    /// The size of the resource in bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,

    /// The SHA3-256 hash of the resource.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hash: Option<&'a ByteArrayB64<32>>,

    /// Metadata associated with this resource.
    /// This can include additional information such as creation date, author, etc.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<&'a Map<String, Json>>,
}

impl<'a> From<&'a Resource> for ResourceRef<'a> {
    fn from(resource: &'a Resource) -> Self {
        Self {
            _id: resource._id,
            tags: &resource.tags,
            name: &resource.name,
            description: resource.description.as_ref(),
            uri: resource.uri.as_ref(),
            mime_type: resource.mime_type.as_ref(),
            blob: resource.blob.as_ref(),
            size: resource.size,
            hash: resource.hash.as_ref(),
            metadata: resource.metadata.as_ref(),
        }
    }
}

/// Updates resource metadata before persistence.
///
/// Binary resources receive a SHA3-256 hash. New resources (`_id == 0`) also
/// receive `user` and `created_at` metadata.
pub fn update_resources(user: &Principal, resources: Vec<Resource>) -> Vec<Resource> {
    let user = user.to_string();
    let utc = format_created_at(Timestamp::now());
    resources
        .into_iter()
        .map(|mut r| {
            if let Some(blob) = &r.blob {
                let hash: [u8; 32] = Sha3_256::digest(blob.as_slice()).into();
                r.hash = Some(hash.into());
            }

            if r._id == 0 {
                let meta = r.metadata.get_or_insert_with(Map::new);
                meta.insert("user".to_string(), user.clone().into());
                meta.insert("created_at".to_string(), utc.clone().into());
            }
            r
        })
        .collect()
}

fn format_created_at(timestamp: Timestamp) -> String {
    // Keep the fractional-second widths used in persisted resource metadata.
    let nanos = timestamp.subsec_nanosecond().unsigned_abs();
    let precision = match nanos {
        0 => 0,
        n if n.is_multiple_of(1_000_000) => 3,
        n if n.is_multiple_of(1_000) => 6,
        _ => 9,
    };
    format!("{:.precision$}", timestamp.display_with_offset(Offset::UTC))
}

/// Removes and returns resources matching any of the supported tags.
///
/// The order of selected resources and remaining resources is preserved. If the
/// first tag is `*`, all resources are selected.
pub fn select_resources(resources: &mut Vec<Resource>, tags: &[String]) -> Vec<Resource> {
    if tags.is_empty() {
        return Vec::new();
    }

    if tags.first().map(|s| s.as_str()) == Some("*") {
        return std::mem::take(resources);
    }

    // Tag lists are tiny, so a linear scan beats building a set.
    resources
        .extract_if(.., |resource| {
            resource.tags.iter().any(|tag| tags.contains(tag))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::resource;

    fn metadata(key: &str, value: &str) -> Map<String, Json> {
        let mut map = Map::new();
        map.insert(key.to_string(), Json::from(value));
        map
    }

    #[test]
    fn select_resources_preserves_selected_and_remaining_order() {
        let mut resources = vec![
            resource(1, &["text"]),
            resource(2, &["image"]),
            resource(3, &["text", "code"]),
            resource(4, &["audio"]),
        ];
        let tags = vec!["text".to_string(), "audio".to_string()];

        let selected = select_resources(&mut resources, &tags);

        assert_eq!(
            selected
                .iter()
                .map(|resource| resource._id)
                .collect::<Vec<_>>(),
            vec![1, 3, 4]
        );
        assert_eq!(
            resources
                .iter()
                .map(|resource| resource._id)
                .collect::<Vec<_>>(),
            vec![2]
        );
    }

    #[test]
    fn select_resources_wildcard_takes_all_resources() {
        let mut resources = vec![resource(1, &["text"]), resource(2, &["image"])];
        let tags = vec!["*".to_string()];

        let selected = select_resources(&mut resources, &tags);

        assert_eq!(
            selected
                .iter()
                .map(|resource| resource._id)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(resources.is_empty());
    }

    #[test]
    fn update_resources_adds_metadata_and_hashes_binary_resources() {
        let user = Principal::from_text("aaaaa-aa").unwrap();
        let existing = Resource {
            _id: 7,
            name: "existing".to_string(),
            tags: vec!["text".to_string()],
            metadata: Some(metadata("kept", "yes")),
            ..Default::default()
        };
        let new_binary = Resource {
            _id: 0,
            name: "new".to_string(),
            tags: vec!["image".to_string()],
            blob: Some(ByteBufB64(vec![1, 2, 3])),
            ..Default::default()
        };

        let updated = update_resources(&user, vec![existing, new_binary]);

        assert_eq!(updated[0]._id, 7);
        assert_eq!(
            updated[0]
                .metadata
                .as_ref()
                .and_then(|meta| meta.get("kept"))
                .and_then(|value| value.as_str()),
            Some("yes")
        );
        assert!(
            updated[0]
                .metadata
                .as_ref()
                .and_then(|meta| meta.get("created_at"))
                .is_none()
        );

        let new_meta = updated[1].metadata.as_ref().unwrap();
        assert_eq!(
            new_meta.get("user").and_then(|value| value.as_str()),
            Some(user.to_string().as_str())
        );
        assert!(
            new_meta
                .get("created_at")
                .and_then(|value| value.as_str())
                .is_some_and(
                    |value| value.ends_with("+00:00") && value.parse::<Timestamp>().is_ok()
                )
        );
        // SHA3-256 of `[1, 2, 3]`: persisted hashes must stay comparable.
        let expected: [u8; 32] = [
            0xfd, 0x17, 0x80, 0xa6, 0xfc, 0x9e, 0xe0, 0xda, 0xb2, 0x6c, 0xeb, 0x4b, 0x39, 0x41,
            0xab, 0x03, 0xe6, 0x6c, 0xcd, 0x97, 0x0d, 0x1d, 0xb9, 0x16, 0x12, 0xc6, 0x6d, 0xf4,
            0x51, 0x5b, 0x0a, 0x0a,
        ];
        assert_eq!(updated[1].hash, Some(expected.into()));
    }

    #[test]
    fn created_at_retains_numeric_utc_offset_and_fractional_widths() {
        for (nanos, expected) in [
            (0, "1970-01-01T00:00:00+00:00"),
            (100_000_000, "1970-01-01T00:00:00.100+00:00"),
            (123_400_000, "1970-01-01T00:00:00.123400+00:00"),
            (123_456_780, "1970-01-01T00:00:00.123456780+00:00"),
        ] {
            assert_eq!(
                format_created_at(Timestamp::new(0, nanos).unwrap()),
                expected
            );
        }
    }

    #[test]
    fn resource_ref_serializes_optional_metadata_without_owned_blob_copy() {
        let hash: ByteArrayB64<32> = [9u8; 32].into();
        let resource = Resource {
            _id: 42,
            tags: vec!["text".to_string()],
            name: "doc".to_string(),
            description: Some("description".to_string()),
            uri: Some("file://doc.txt".to_string()),
            mime_type: Some("text/plain".to_string()),
            blob: Some(ByteBufB64(b"hello".to_vec())),
            size: Some(5),
            hash: Some(hash),
            metadata: Some(metadata("source", "unit")),
        };

        let view = ResourceRef::from(&resource);
        assert_eq!(view._id, 42);
        assert_eq!(view.tags, &["text".to_string()]);
        assert_eq!(view.description.map(String::as_str), Some("description"));
        assert_eq!(view.uri.map(String::as_str), Some("file://doc.txt"));
        assert_eq!(view.mime_type.map(String::as_str), Some("text/plain"));
        assert_eq!(view.blob.unwrap().0.as_slice(), b"hello");
        assert_eq!(view.size, Some(5));
        assert_eq!(view.hash, Some(&hash));
        assert_eq!(
            view.metadata
                .unwrap()
                .get("source")
                .and_then(|value| value.as_str()),
            Some("unit")
        );

        let json = serde_json::to_value(view).unwrap();
        assert_eq!(json["_id"], 42);
        assert_eq!(json["name"], "doc");
        assert_eq!(json["size"], 5);
    }
}
