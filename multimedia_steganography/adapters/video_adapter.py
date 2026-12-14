import os, subprocess, tempfile, shutil
from pathlib import Path
from PIL import Image

from core.bitstream import (
    bytes_to_bits, bits_to_bytes, build_header, parse_header,
    HEADER_SIZE, shuffled_indices,
)
from core.media import MediaAdapter


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def _ffprobe_fps(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ], text=True).strip()
    num, den = out.split("/")
    return float(num) / float(den)


class VideoAdapter(MediaAdapter):
    name = "video"

    def capacity_bytes(self, path):
        """Capacity = one frame's LSB capacity × number of frames."""
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "f"
            frames_dir.mkdir()
            _ffmpeg("-i", path, "-qscale:v", "2", str(frames_dir / "%06d.png"))
            first = sorted(frames_dir.glob("*.png"))[0]
            img = Image.open(first).convert("RGB")
            per_frame = (img.width * img.height * 3) // 8
            count = len(list(frames_dir.glob("*.png")))
            return per_frame * count - HEADER_SIZE

    def encode(self, cover_path, out_path, payload, password):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            frames_dir = tmp / "frames"; frames_dir.mkdir()
            stego_dir = tmp / "stego";   stego_dir.mkdir()

            # 1. decode video -> PNG frames
            _ffmpeg("-i", cover_path, "-qscale:v", "2", str(frames_dir / "%06d.png"))
            frame_paths = sorted(frames_dir.glob("*.png"))

            # 2. build bitstream, walk frames in shuffled frame order
            data = build_header(payload) + payload
            bits = list(bytes_to_bits(data))

            frame_order = shuffled_indices(len(frame_paths), password)
            frame_width = frame_height = None
            bit_idx = 0

            for fi in frame_order:
                if bit_idx >= len(bits):
                    break
                fp = frame_paths[fi]
                img = Image.open(fp).convert("RGB")
                frame_width, frame_height = img.size
                flat = [c for px in img.get_flattened_data() for c in px]

                # also shuffle channels within each frame
                ch_order = shuffled_indices(len(flat), password + str(fi))
                for ch_idx in ch_order:
                    if bit_idx >= len(bits):
                        break
                    flat[ch_idx] = (flat[ch_idx] & 0xFE) | bits[bit_idx]
                    bit_idx += 1

                new_px = [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
                out_img = Image.new("RGB", img.size)
                out_img.putdata(new_px)
                out_img.save(stego_dir / fp.name)

            # copy unused frames verbatim
            for fp in frame_paths:
                if not (stego_dir / fp.name).exists():
                    shutil.copy(fp, stego_dir / fp.name)

            fps = _ffprobe_fps(cover_path)

            # 3. re-encode video, COPY audio stream to preserve sync
            _ffmpeg(
                "-framerate", str(fps),
                "-i", str(stego_dir / "%06d.png"),
                "-i", cover_path,
                "-map", "0:v:0", "-map", "1:a?",
                "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast",
                "-c:a", "copy",
                "-pix_fmt", "yuv420p",
                str(out_path),
            )

    def decode(self, stego_path, password):
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"; frames_dir.mkdir()
            _ffmpeg("-i", stego_path, str(frames_dir / "%06d.png"))
            frame_paths = sorted(frames_dir.glob("*.png"))

            # read header from first frame (must use same frame_order)
            frame_order = shuffled_indices(len(frame_paths), password)

            def read_bits_from_frames(nbits):
                out = []
                idx = 0
                for fi in frame_order:
                    if idx >= nbits:
                        break
                    img = Image.open(frame_paths[fi]).convert("RGB")
                    flat = [c for px in img.get_flattened_data() for c in px]
                    ch_order = shuffled_indices(len(flat), password + str(fi))
                    for ch_idx in ch_order:
                        if idx >= nbits:
                            break
                        out.append(flat[ch_idx] & 1)
                        idx += 1
                return out

            header_bits = read_bits_from_frames(HEADER_SIZE * 8)
            payload_size = parse_header(bits_to_bytes(header_bits))
            total_bits = (HEADER_SIZE + payload_size) * 8
            bits = read_bits_from_frames(total_bits)
            return bits_to_bytes(bits)[HEADER_SIZE:]

    def quality(self, cover_path, stego_path):
        # Mean PSNR across a few sampled frames
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a").mkdir(); (tmp / "b").mkdir()
            _ffmpeg("-i", cover_path, str(tmp / "a" / "%06d.png"))
            _ffmpeg("-i", stego_path, str(tmp / "b" / "%06d.png"))
            a_frames = sorted((tmp / "a").glob("*.png"))
            b_frames = sorted((tmp / "b").glob("*.png"))
            psnrs = []
            for fa, fb in zip(a_frames[:10], b_frames[:10]):  # sample 10 frames
                a = np.asarray(Image.open(fa).convert("RGB"), float)
                b = np.asarray(Image.open(fb).convert("RGB"), float)
                mse = np.mean((a - b) ** 2)
                psnrs.append(float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse))
        return {"psnr_mean": float(np.mean(psnrs)),
                "frames_sampled": len(psnrs)}