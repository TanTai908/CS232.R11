
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from core.bitstream import (
    bytes_to_bits,
    bits_to_bytes,
    build_header,
    parse_header,
    HEADER_SIZE,
    shuffled_indices,
)
from core.media import MediaAdapter


def _ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        check=True,
    )


def _ffprobe(path, entries):
    return subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", f"stream={entries}",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()


def _video_info(path):
    fps_text = _ffprobe(path, "r_frame_rate")
    width_text = _ffprobe(path, "width")
    height_text = _ffprobe(path, "height")

    num, den = fps_text.split("/")

    if int(den) == 0:
        raise ValueError("Invalid video frame rate.")

    fps = int(num) / int(den)
    width = int(width_text)
    height = int(height_text)

    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("Invalid video properties.")

    return fps, width, height


def _decode_frames(video_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    _ffmpeg(
        "-i", str(video_path),
        "-map", "0:v:0",
        "-fps_mode", "passthrough",
        str(output_dir / "%06d.png"),
    )

    frames = sorted(output_dir.glob("*.png"))

    if not frames:
        raise ValueError("Video contains no decodable frames.")

    return frames


class VideoAdapter(MediaAdapter):
    name = "video"

    def capacity_bytes(self, path):
        with tempfile.TemporaryDirectory() as tmp:
            frames = _decode_frames(
                path,
                Path(tmp) / "frames",
            )

            total_channels = 0

            for frame_path in frames:
                with Image.open(frame_path) as img:
                    rgb = np.asarray(img.convert("RGB"))

                total_channels += rgb.size

            return max(
                0,
                total_channels // 8 - HEADER_SIZE,
            )

    def encode(self, cover_path, out_path, payload, password):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            frames_dir = tmp / "frames"
            stego_dir = tmp / "stego"

            frame_paths = _decode_frames(
                cover_path,
                frames_dir,
            )

            # Prepare header and payload.
            data = build_header(payload) + payload
            bits = np.fromiter(
                bytes_to_bits(data),
                dtype=np.uint8,
            )

            # Calculate actual capacity.
            total_channels = 0

            for fp in frame_paths:
                with Image.open(fp) as img:
                    total_channels += (
                        img.width * img.height * 3
                    )

            if len(bits) > total_channels:
                raise ValueError(
                    "Payload exceeds video capacity."
                )

            stego_dir.mkdir()

            frame_order = shuffled_indices(
                len(frame_paths),
                password,
            )

            bit_idx = 0

            for fi in frame_order:
                fp = frame_paths[fi]

                with Image.open(fp) as img:
                    rgb = np.array(
                        img.convert("RGB"),
                        dtype=np.uint8,
                    )

                flat = rgb.reshape(-1)

                channel_order = shuffled_indices(
                    flat.size,
                    password + str(fi),
                )

                count = min(
                    len(channel_order),
                    len(bits) - bit_idx,
                )

                if count > 0:
                    indices = np.asarray(
                        channel_order[:count],
                        dtype=np.intp,
                    )

                    flat[indices] = (
                        (flat[indices] & 0xFE)
                        | bits[bit_idx:bit_idx + count]
                    )

                    bit_idx += count

                Image.fromarray(
                    flat.reshape(rgb.shape),
                    mode="RGB",
                ).save(stego_dir / fp.name)

                if bit_idx >= len(bits):
                    break

            if bit_idx != len(bits):
                raise ValueError(
                    "Not all payload bits were embedded."
                )

            # Copy remaining unchanged frames.
            for fp in frame_paths:
                target = stego_dir / fp.name

                if not target.exists():
                    with Image.open(fp) as img:
                        img.save(target, format="PNG")

            fps, _, _ = _video_info(cover_path)

            # Lossless FFV1 video, preserving original audio.
            _ffmpeg(
                "-framerate", str(fps),
                "-i", str(stego_dir / "%06d.png"),
                "-i", str(cover_path),
                "-map", "0:v:0",
                "-map", "1:a?",
                "-c:v", "ffv1",
                "-level", "3",
                "-pix_fmt", "bgr0",
                "-c:a", "copy",
                "-fps_mode", "passthrough",
                str(out_path),
            )

    def decode(self, stego_path, password):
        with tempfile.TemporaryDirectory() as tmp:
            frame_paths = _decode_frames(
                stego_path,
                Path(tmp) / "frames",
            )

            frame_order = shuffled_indices(
                len(frame_paths),
                password,
            )

            def read_bits(nbits):
                output = []

                for fi in frame_order:
                    if len(output) >= nbits:
                        break

                    with Image.open(frame_paths[fi]) as img:
                        rgb = np.asarray(
                            img.convert("RGB"),
                            dtype=np.uint8,
                        )

                    flat = rgb.reshape(-1)

                    channel_order = shuffled_indices(
                        flat.size,
                        password + str(fi),
                    )

                    count = min(
                        len(channel_order),
                        nbits - len(output),
                    )

                    indices = np.asarray(
                        channel_order[:count],
                        dtype=np.intp,
                    )

                    output.extend(
                        (flat[indices] & 1).tolist()
                    )

                if len(output) != nbits:
                    raise ValueError(
                        "Incomplete video payload."
                    )

                return output

            # Read and validate header.
            header_bits = read_bits(HEADER_SIZE * 8)
            header = bits_to_bytes(header_bits)

            payload_size = parse_header(header)

            if payload_size < 0:
                raise ValueError("Invalid payload length.")

            total_bits = (
                HEADER_SIZE + payload_size
            ) * 8

            # Validate available capacity before reading.
            total_channels = 0

            for fp in frame_paths:
                with Image.open(fp) as img:
                    total_channels += (
                        img.width * img.height * 3
                    )

            if total_bits > total_channels:
                raise ValueError(
                    "Declared payload exceeds video capacity."
                )

            all_bits = read_bits(total_bits)

            recovered = bits_to_bytes(all_bits)

            if len(recovered) != HEADER_SIZE + payload_size:
                raise ValueError(
                    "Recovered payload has an invalid length."
                )

            return recovered[HEADER_SIZE:]

    def quality(self, cover_path, stego_path):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            original_frames = _decode_frames(
                cover_path,
                tmp / "original",
            )

            stego_frames = _decode_frames(
                stego_path,
                tmp / "stego",
            )

            if len(original_frames) != len(stego_frames):
                raise ValueError(
                    "Original and stego videos have different frame counts."
                )

            psnrs = []

            for fa, fb in zip(
                original_frames[:10],
                stego_frames[:10],
            ):
                with Image.open(fa) as img:
                    a = np.asarray(
                        img.convert("RGB"),
                        dtype=np.float64,
                    )

                with Image.open(fb) as img:
                    b = np.asarray(
                        img.convert("RGB"),
                        dtype=np.float64,
                    )

                if a.shape != b.shape:
                    raise ValueError(
                        "Original and stego frame dimensions differ."
                    )

                mse = np.mean((a - b) ** 2)

                psnr = (
                100.0
                if mse == 0
                else float(10 * np.log10(255 ** 2 / mse))
            )

                psnrs.append(psnr)

            return {
                "psnr_mean": float(np.mean(psnrs)),
                "frames_sampled": len(psnrs),
            }
