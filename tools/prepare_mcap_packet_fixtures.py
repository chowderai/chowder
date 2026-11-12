"""Print deterministic synthetic MCAP codec fixtures as JSON (no Chowder/PyAV import).

FFmpeg encodes eight 64x48 test-pattern frames with B-frames. ffprobe supplies
packet boundaries and the independent presentation-order packet positions.
The frozen output lets runtime tests require neither an encoder nor ffprobe.
"""

import base64
import json
import subprocess


def fixture(codec: str) -> dict:
    encoder, container = ("libx264", "h264") if codec == "h264" else ("libx265", "hevc")
    parameters = "aud=1:bframes=2:b-adapt=0:keyint=8:min-keyint=8:scenecut=0"
    if codec == "hevc":
        parameters += ":pools=1:frame-threads=1:log-level=error"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=4",
        "-frames:v",
        "8",
        "-c:v",
        encoder,
        "-threads",
        "1",
        "-preset",
        "fast",
        "-x264-params" if codec == "h264" else "-x265-params",
        parameters,
        "-f",
        container,
        "pipe:1",
    ]
    encoded = subprocess.run(command, check=True, capture_output=True).stdout

    def probe(section: str) -> list[dict]:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-f",
                container,
                "-i",
                "pipe:0",
                f"-show_{section}",
                "-of",
                "json",
            ],
            input=encoded,
            check=True,
            capture_output=True,
        )
        return json.loads(result.stdout)[section]

    packets = probe("packets")
    frames = probe("frames")
    positions = {int(packet["pos"]): index for index, packet in enumerate(packets)}
    assert len(packets) == len(frames) == 8
    assert any(frame["pict_type"] == "B" for frame in frames)
    return {
        "command": command,
        "codec": codec,
        "width": 64,
        "height": 48,
        "packets": [
            base64.b64encode(encoded[int(p["pos"]) : int(p["pos"]) + int(p["size"])]).decode()
            for p in packets
        ],
        "presentation_tokens": [positions[int(frame["pkt_pos"])] for frame in frames],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "generator": subprocess.run(
                    ["ffmpeg", "-version"], check=True, capture_output=True, text=True
                ).stdout.splitlines()[0],
                "fixtures": [fixture("h264"), fixture("hevc")],
            },
            indent=2,
        )
    )
