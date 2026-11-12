Chowder native media reader: third-party source and license delivery

The wheel dynamically links its bundled FFmpeg, dav1d and libjpeg-turbo
libraries. The adjacent ffmpeg/, dav1d/ and jpeg/ directories contain the exact
unmodified source archives and upstream license notices. build.json records
source checksums, build commands, tools and pre-repair library checksums.
ffmpeg-config.h and ffmpeg-config.mak preserve the actual build configuration.
build_reader_runtime.py is the pinned build recipe; archive inputs support an
offline rebuild. The recipe requires a C/C++ toolchain, NASM, pkg-config, CMake,
make, Meson 1.9.1 and Ninja 1.13.0; Linux also needs zlib/bzip2 development headers.
Select all four supplied archives using --ffmpeg, --dav1d, --jpeg and --nvcodec, plus a
scratch --work-parent directory. Build library versions and source hashes are
declared in that script and verified before extraction.

FFmpeg: https://ffmpeg.org/
This build disables GPL, nonfree and version3 components; the upstream LGPL 2.1
license is in ffmpeg/COPYING.LGPLv2.1. Other upstream license files are retained
as source documentation, not a claim that GPL components are enabled.

dav1d: https://code.videolan.org/videolan/dav1d
See dav1d/COPYING for its BSD license.

libjpeg-turbo: https://libjpeg-turbo.org/
See jpeg/LICENSE.md and jpeg/README.ijg for applicable licenses.
This software is based in part on the work of the Independent JPEG Group.

nv-codec-headers: https://github.com/FFmpeg/nv-codec-headers
Linux builds use these headers for FFmpeg's NVDEC integration. The pinned
revision has no standalone LICENSE; each header carries its own copyright and
permission notice. Exact copies are provided in nvcodec/include/ffnvcodec/,
alongside the complete corresponding source archive. Both platforms ship this
source/notice payload; only Linux enables NVDEC. NVIDIA drivers are not bundled.

Linux wheel repair may also bundle the platform bzip2 shared library. Its
upstream notice is in notices/bzip2.txt. System-provided dependencies remain
identified by each platform's loader metadata and package license notices.

This payload records distribution provenance and reproducing the native
libraries. Packaging checks are not a general legal or codec-patent clearance.
