//! Descriptor-owned local source. Never reopens a mutable pathname and never
//! changes the shared file offset when another decoder or hash reader seeks.

use std::fs::{File, Metadata};
use std::io;
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::fs::{FileExt, MetadataExt};

#[derive(PartialEq, Eq)]
struct Identity {
    device: u64,
    inode: u64,
    size: u64,
    modified: (i64, i64),
    changed: Option<(i64, i64)>,
}

impl Identity {
    fn capture(metadata: &Metadata, strict: bool) -> Self {
        // Match the existing media policy: pathname replacement may change the
        // unlinked old inode's ctime without changing its bytes. Frame-only
        // descriptor reads permit that; transcript/cache identity stays strict.
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            size: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: strict.then(|| (metadata.ctime(), metadata.ctime_nsec())),
        }
    }
}

pub(crate) struct LocalSource {
    file: File,
    identity: Identity,
}

/// Linux `statfs` magic numbers of network and FUSE filesystems: NFS, SMB,
/// SMB2, CIFS, FUSE, Ceph, 9P, AFS, kAFS, Coda, NCP, Lustre, GPFS, BeeGFS.
#[cfg(any(target_os = "linux", test))]
const NETWORK_MAGIC: [u32; 14] = [
    0x6969,
    0x517B,
    0xFE53_4D42,
    0xFF53_4D42,
    0x6573_5546,
    0x00C3_6400,
    0x0102_1997,
    0x5346_414F,
    0x6B41_4653,
    0x7375_7245,
    0x564C,
    0x0BD0_0BD0,
    0x4750_4653,
    0x1983_0326,
];

/// macOS `statfs` type names of network and FUSE filesystems.
#[cfg(any(target_os = "macos", test))]
const NETWORK_NAMES: [&[u8]; 7] = [
    b"nfs", b"smbfs", b"afpfs", b"webdav", b"macfuse", b"osxfuse", b"fusefs",
];

/// Whether `file` lives on a network or FUSE filesystem, from one `fstatfs`.
/// Unknown platforms and failed calls count as local.
fn network_filesystem(file: &File) -> bool {
    use std::os::fd::AsRawFd;
    let mut stat = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: a live descriptor and a statfs-sized output buffer.
    if unsafe { libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return false;
    }
    // SAFETY: fstatfs succeeded and initialized the buffer.
    let stat = unsafe { stat.assume_init() };
    #[cfg(target_os = "linux")]
    {
        // The magic is 32 bits; `f_type`'s width and sign vary by target, so
        // compare its low 32 bits rather than sign-extending a 32-bit value.
        #[allow(clippy::unnecessary_cast)]
        let magic = stat.f_type as u32;
        NETWORK_MAGIC.contains(&magic)
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: f_fstypename is a NUL-terminated C string in the buffer.
        let name = unsafe { std::ffi::CStr::from_ptr(stat.f_fstypename.as_ptr()) };
        NETWORK_NAMES.contains(&name.to_bytes())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = stat;
        false
    }
}

impl LocalSource {
    pub(super) fn from_fd(fd: RawFd, strict: bool) -> io::Result<Self> {
        // SAFETY: fcntl validates the supplied integer descriptor in the kernel;
        // no Rust reference is constructed from a possibly invalid caller fd.
        // A successful duplicate is owned exclusively by the returned File.
        let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if duplicate < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(duplicate) };
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "native local byte sources require a regular file",
            ));
        }
        Ok(Self {
            file,
            identity: Identity::capture(&metadata, strict),
        })
    }

    pub(super) fn size(&self) -> u64 {
        self.identity.size
    }

    /// On a network or FUSE filesystem, where a "local" range read is a
    /// remote one. Asked only when a request decides whether to pull ranges.
    pub(super) fn network(&self) -> bool {
        network_filesystem(&self.file)
    }

    pub(super) fn validate(&self) -> io::Result<()> {
        let actual = Identity::capture(&self.file.metadata()?, self.identity.changed.is_some());
        if self.identity != actual {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "media source changed during incremental processing",
            ));
        }
        Ok(())
    }

    pub(super) fn read_exact_at(&self, output: &mut [u8], offset: u64) -> io::Result<()> {
        self.file.read_exact_at(output, offset)?;
        // Do not expose bytes if the descriptor's version changed during a read.
        self.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_and_fuse_filesystems_are_not_local() {
        // NFS, CIFS (high bit set: a sign-extended 32-bit f_type would miss
        // it), FUSE, GPFS, BeeGFS, kAFS.
        for magic in [
            0x6969,
            0xFF53_4D42,
            0x6573_5546,
            0x4750_4653,
            0x1983_0326,
            0x6B41_4653,
        ] {
            assert!(NETWORK_MAGIC.contains(&magic), "{magic:#x}");
        }
        // ext4, XFS, Btrfs, tmpfs, overlayfs.
        for magic in [0xEF53, 0x5846_5342, 0x9123_683E, 0x0102_1994, 0x794C_7630] {
            assert!(!NETWORK_MAGIC.contains(&magic), "{magic:#x}");
        }
        assert!(NETWORK_NAMES.contains(&&b"nfs"[..]) && NETWORK_NAMES.contains(&&b"macfuse"[..]));
        assert!(!NETWORK_NAMES.contains(&&b"apfs"[..]));
        // A scratch file on the test host's own disk is local.
        let path = std::env::temp_dir().join(format!("chowder-local-{}", std::process::id()));
        let file = File::create(&path).unwrap();
        let local = network_filesystem(&file);
        std::fs::remove_file(&path).unwrap();
        assert!(!local);
    }
}
