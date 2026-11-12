//! Existing complete-source SHA-256 observation contract, shared by Python
//! readers and native cursors. Retains hash state only, never source bytes.

use ring::digest::Context;
use std::io;
use std::sync::{Mutex, MutexGuard};

use crate::content_hash::{lower_hex, sha256_context};

#[derive(Clone)]
struct State {
    hasher: Context,
    covered: u64,
    verified: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            hasher: sha256_context(),
            covered: 0,
            verified: false,
        }
    }
}

pub(crate) struct SourceDigest {
    size: u64,
    state: Mutex<State>,
}

impl SourceDigest {
    pub(crate) fn new(size: u64) -> Self {
        Self {
            size,
            state: Mutex::new(State::default()),
        }
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    fn lock(&self) -> io::Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| io::Error::other("source digest lock poisoned"))
    }

    pub(crate) fn observe(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        let end = offset
            .checked_add(data.len() as u64)
            .filter(|end| *end <= self.size)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid media range response")
            })?;
        let mut state = self.lock()?;
        // Overlaps are hashed exactly once. A seek ahead never invents missing
        // bytes or stores an unbounded collection of out-of-order ranges.
        if offset <= state.covered && state.covered < end {
            let skip = (state.covered - offset) as usize;
            state.hasher.update(&data[skip..]);
            state.covered = end;
        }
        Ok(())
    }

    pub(crate) fn covered(&self) -> io::Result<u64> {
        Ok(self.lock()?.covered)
    }

    pub(crate) fn observed(&self) -> io::Result<Option<String>> {
        let state = self.lock()?;
        Ok((state.covered == self.size).then(|| lower_hex(state.hasher.clone().finish().as_ref())))
    }

    pub(crate) fn verified(&self) -> io::Result<Option<String>> {
        let state = self.lock()?;
        Ok(state
            .verified
            .then(|| lower_hex(state.hasher.clone().finish().as_ref())))
    }

    /// Publish a separately completed fresh verification pass. Metadata checks
    /// remain with the source owner; mere observed coverage is not verification.
    pub(crate) fn install_verified(&self, fresh: &Self) -> io::Result<String> {
        let mut replacement = fresh.lock()?.clone();
        if fresh.size != self.size || replacement.covered != self.size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incomplete source verification",
            ));
        }
        replacement.verified = true;
        let digest = lower_hex(replacement.hasher.clone().finish().as_ref());
        // Never hold two digest locks, including when fresh and self alias.
        *self.lock()? = replacement;
        Ok(digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlaps_gaps_and_repeated_reads_preserve_sha256() {
        let digest = SourceDigest::new(8);
        digest.observe(0, b"abc").unwrap();
        digest.observe(5, b"fgh").unwrap();
        assert_eq!(digest.covered().unwrap(), 3);
        assert!(digest.observed().unwrap().is_none());
        digest.observe(1, b"bcdefgh").unwrap();
        let expected = crate::content_hash::sha256_hex(b"abcdefgh");
        assert_eq!(digest.observed().unwrap(), Some(expected.clone()));
        digest.observe(0, b"abcdefgh").unwrap();
        assert_eq!(digest.observed().unwrap(), Some(expected));
        assert!(digest.verified().unwrap().is_none());
    }

    #[test]
    fn invalid_observations_and_incomplete_verification_do_not_change_state() {
        let digest = SourceDigest::new(8);
        digest.observe(0, b"abc").unwrap();
        for (offset, bytes) in [(7, b"xx".as_slice()), (u64::MAX, b"x"), (9, b"")] {
            assert!(digest.observe(offset, bytes).is_err());
        }
        assert_eq!(digest.covered().unwrap(), 3);
        assert!(digest.install_verified(&digest).is_err());
        let wrong_size = SourceDigest::new(0);
        assert!(digest.install_verified(&wrong_size).is_err());
        assert!(digest.verified().unwrap().is_none());
    }

    #[test]
    fn fresh_verification_is_shared_without_relabeling_cold_observation() {
        let digest = SourceDigest::new(3);
        digest.observe(0, b"old").unwrap();
        assert!(digest.verified().unwrap().is_none());
        let fresh = SourceDigest::new(3);
        fresh.observe(0, b"new").unwrap();
        let expected = crate::content_hash::sha256_hex(b"new");
        assert_eq!(digest.install_verified(&fresh).unwrap(), expected);
        assert_eq!(digest.verified().unwrap(), Some(expected.clone()));
        assert_eq!(digest.observed().unwrap(), Some(expected));
    }

    #[test]
    fn empty_sources_have_the_standard_empty_digest() {
        let digest = SourceDigest::new(0);
        assert_eq!(
            digest.observed().unwrap(),
            Some(crate::content_hash::sha256_hex(b""))
        );
        assert!(digest.verified().unwrap().is_none());
        // Aliasing cannot deadlock the verification install.
        digest.install_verified(&digest).unwrap();
        assert!(digest.verified().unwrap().is_some());
    }
}
