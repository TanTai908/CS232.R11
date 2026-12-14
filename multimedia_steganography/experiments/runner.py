"""
Run controlled steganography experiments and dump results to CSV/JSON.

Usage:
    python -m experiments.runner --covers data/covers --secrets data/secrets \
        --out results
"""
import argparse, csv, json, os, time, zlib
from pathlib import Path

from PIL import Image
import numpy as np

from core.crypto import encrypt_payload, decrypt_payload
from metrics import psnr, ssim_score, chi_square_lsb_score
from adapters.image_adapter import ImageAdapter
from adaptive import AdaptiveImageAdapter


METHODS = {
    "standard_lsb": ImageAdapter(),
    "adaptive_lsb": AdaptiveImageAdapter(),
}

PAYLOAD_SIZES = [("small", 1_000), ("medium", 50_000), ("large", 200_000)]


def make_payload(size: int) -> bytes:
    return os.urandom(size)


def run_one(cover_path: Path, method_name: str, size_label: str,
            payload_bytes: int, password: str, out_dir: Path) -> dict:
    adapter = METHODS[method_name]
    payload = make_payload(payload_bytes)
    compressed = zlib.compress(payload, level=9)
    encrypted = encrypt_payload(compressed, password)

    try:
        cap = adapter.capacity_bytes(str(cover_path))
    except Exception as e:
        return {"status": "capacity_error", "error": str(e),
                "method": method_name, "cover": cover_path.name,
                "size_label": size_label}

    if len(encrypted) > cap:
        return {"status": "skipped_too_large",
                "method": method_name, "cover": cover_path.name,
                "size_label": size_label,
                "payload_size": payload_bytes,
                "capacity": cap, "required": len(encrypted)}

    stego_path = out_dir / f"{cover_path.stem}__{method_name}__{size_label}.png"

    t0 = time.perf_counter()
    adapter.encode(str(cover_path), str(stego_path), encrypted, password)
    t_embed = time.perf_counter() - t0

    t0 = time.perf_counter()
    extracted = adapter.decode(str(stego_path), password)
    t_extract = time.perf_counter() - t0

    recovered = zlib.decompress(decrypt_payload(extracted, password))
    ok = recovered == payload

    q = adapter.quality(str(cover_path), str(stego_path))
    chi = chi_square_lsb_score(str(stego_path))
    chi_cover = chi_square_lsb_score(str(cover_path))

    return {
        "status": "ok" if ok else "roundtrip_failed",
        "method": method_name,
        "cover": cover_path.name,
        "size_label": size_label,
        "payload_size": payload_bytes,
        "encrypted_size": len(encrypted),
        "capacity": cap,
        "psnr": round(q.get("psnr", float("nan")), 3),
        "ssim": round(q.get("ssim", float("nan")), 6),
        "chi_square_stego": round(chi, 3),
        "chi_square_cover": round(chi_cover, 3),
        "embed_seconds": round(t_embed, 4),
        "extract_seconds": round(t_extract, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--covers", default="data/covers")
    ap.add_argument("--out", default="results")
    ap.add_argument("--password", default="benchmark-password")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stego_dir = out_dir / "stego"
    stego_dir.mkdir(exist_ok=True)

    covers = [p for p in Path(args.covers).iterdir()
              if p.suffix.lower() in {".png", ".bmp", ".tiff"}]
    if not covers:
        raise SystemExit(f"No covers found in {args.covers}")

    rows = []
    for cover in covers:
        print(f"\n=== {cover.name} ===")
        for method_name in METHODS:
            for label, size in PAYLOAD_SIZES:
                print(f"  {method_name} / {label} ({size:,} B) ... ", end="", flush=True)
                row = run_one(cover, method_name, label, size,
                              args.password, stego_dir)
                print(row["status"])
                rows.append(row)

    csv_path = out_dir / "results.csv"
    fieldnames = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"\nWrote {csv_path} and {json_path}")
    print(f"Wrote {len(rows)} rows across {len(covers)} covers.")


if __name__ == "__main__":
    main()