use super::*;

pub(crate) fn framed_key(operation: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[KEY_FORMAT_VERSION]);
    hasher.update(&(operation.len() as u64).to_le_bytes());
    hasher.update(operation);
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    *hasher.finalize().as_bytes()
}

pub(super) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) fn recency_key(accessed_ms: u64, key: &[u8; 32]) -> [u8; 40] {
    let mut recency = [0u8; 40];
    recency[..8].copy_from_slice(&accessed_ms.to_be_bytes());
    recency[8..].copy_from_slice(key);
    recency
}
