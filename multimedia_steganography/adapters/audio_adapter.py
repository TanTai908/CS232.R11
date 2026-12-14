import wave, struct, os
from core.bitstream import (
    bytes_to_bits, bits_to_bytes, build_header, parse_header,
    HEADER_SIZE, shuffled_indices,
)
from core.media import MediaAdapter


class AudioAdapter(MediaAdapter):
    name = "audio"
    SAMPLE_WIDTH = 2  # 16-bit PCM only (enforce in UI)

    def _read(self, path):
        with wave.open(path, "rb") as w:
            params = w.getparams()
            if params.sampwidth != self.SAMPLE_WIDTH:
                raise ValueError("Only 16-bit PCM WAV is supported.")
            frames = w.readframes(w.getnframes())
        samples = list(struct.unpack(f"<{len(frames)//2}h", frames))
        return params, samples

    def _write(self, path, params, samples):
        with wave.open(path, "wb") as w:
            w.setparams(params)
            w.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    def capacity_bytes(self, path):
        _, samples = self._read(path)
        return len(samples) // 8 - HEADER_SIZE

    def encode(self, cover_path, out_path, payload, password):
        params, samples = self._read(cover_path)
        data = build_header(payload) + payload
        bits = list(bytes_to_bits(data))
        if len(bits) > len(samples):
            raise ValueError("Payload too large for audio carrier.")

        order = shuffled_indices(len(samples), password)
        for bit_idx, s_idx in enumerate(order):
            if bit_idx >= len(bits):
                break
            samples[s_idx] = (samples[s_idx] & ~1) | bits[bit_idx]

        self._write(out_path, params, samples)

    def decode(self, stego_path, password):
        _, samples = self._read(stego_path)
        order = shuffled_indices(len(samples), password)

        header_bits = [samples[order[i]] & 1 for i in range(HEADER_SIZE * 8)]
        payload_size = parse_header(bits_to_bytes(header_bits))

        total_bits = (HEADER_SIZE + payload_size) * 8
        if total_bits > len(order):
            raise ValueError("Corrupted header or wrong password.")
        bits = [samples[order[i]] & 1 for i in range(total_bits)]
        return bits_to_bytes(bits)[HEADER_SIZE:]

    def quality(self, cover_path, stego_path):
        # For audio, use SNR instead of PSNR
        import numpy as np
        _, a = self._read(cover_path)
        _, b = self._read(stego_path)
        a, b = np.array(a, float), np.array(b, float)
        noise = a - b
        snr = 10 * np.log10((a ** 2).sum() / max((noise ** 2).sum(), 1e-9))
        return {"snr": float(snr)}