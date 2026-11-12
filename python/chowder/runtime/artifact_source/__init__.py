"""Provider-aware downloads behind one managed-artifact contract.

Callers retain one facade for validated relative object names, aggregate byte progress,
cancellation, and stable diagnostics. Each private adapter owns its provider's canonical transfer.
"""

from chowder.runtime.artifact_source._dispatch import artifact_source
from chowder.runtime.artifact_source._fsspec import (
    FsspecArtifactSource as FsspecArtifactSource,
)
from chowder.runtime.artifact_source._fsspec import HttpsArtifactSource as HttpsArtifactSource
from chowder.runtime.artifact_source._github import (
    GitHubReleaseArtifactSource as GitHubReleaseArtifactSource,
)
from chowder.runtime.artifact_source._hf_bucket import (
    HfBucketArtifactSource as HfBucketArtifactSource,
)
from chowder.runtime.artifact_source._local import LocalArtifactSource as LocalArtifactSource
from chowder.runtime.artifact_source._paths import artifact_file_path, relative_artifact_path
from chowder.runtime.artifact_source._protocol import (
    ArtifactNotFoundError,
    ArtifactSource,
    CancelCheck,
)
from chowder.runtime.artifact_source._s3 import S3ArtifactSource as S3ArtifactSource

__all__ = [
    "ArtifactNotFoundError",
    "ArtifactSource",
    "CancelCheck",
    "artifact_file_path",
    "artifact_source",
    "relative_artifact_path",
]
