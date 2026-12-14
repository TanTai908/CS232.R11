import io, json, shutil, tempfile, uuid, zlib, os
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from adapters import adapter_for_extension
from core.crypto import encrypt_payload, decrypt_payload

APP_DIR = Path(__file__).resolve().parent
UPLOADS = APP_DIR / "uploads"; UPLOADS.mkdir(exist_ok=True)
OUTPUTS = APP_DIR / "outputs"; OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="Steganography API")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (APP_DIR / "static" / "index.html").read_text()


@app.post("/api/capacity")
async def capacity(file: UploadFile = File(...)):
    ext = file.filename.rsplit(".", 1)[-1].lower()
    try:
        _, media_type = adapter_for_extension(file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    tmp = UPLOADS / f"{uuid.uuid4().hex}.{ext}"
    tmp.write_bytes(await file.read())

    adapter, _ = adapter_for_extension(file.filename)
    try:
        cap = adapter.capacity_bytes(str(tmp))
    except Exception as e:
        raise HTTPException(400, f"Could not analyze cover: {e}")
    finally:
        tmp.unlink(missing_ok=True)

    return {"capacity_bytes": cap, "media_type": media_type}


@app.post("/api/hide")
async def hide(
    cover: UploadFile = File(...),
    secret: UploadFile = File(...),
    password: str = Form(...),
    compress: bool = Form(True),
):
    try:
        adapter, media_type = adapter_for_extension(cover.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    cover_ext = cover.filename.rsplit(".", 1)[-1].lower()
    tmp_cover = UPLOADS / f"{uuid.uuid4().hex}.{cover_ext}"
    tmp_cover.write_bytes(await cover.read())

    original_secret = await secret.read()
    if compress:
        payload = zlib.compress(original_secret, level=9)
    else:
        payload = original_secret

    encrypted = encrypt_payload(payload, password)

    out_ext = "png" if media_type == "image" else ("wav" if media_type == "audio" else "mp4")
    out_path = OUTPUTS / f"stego_{uuid.uuid4().hex}.{out_ext}"

    try:
        cap = adapter.capacity_bytes(str(tmp_cover))
        if len(encrypted) > cap:
            raise HTTPException(
                400,
                f"Payload too large: {len(encrypted)} bytes > capacity {cap} bytes."
            )
        adapter.encode(str(tmp_cover), str(out_path), encrypted, password)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Embedding failed: {e}")
    finally:
        tmp_cover.unlink(missing_ok=True)

    quality = {}
    if media_type != "audio":
        try:
            quality = adapter.quality(str(tmp_cover), str(out_path))
        except Exception:
            pass

    return {
        "download_id": out_path.name,
        "media_type": media_type,
        "payload_bytes": len(original_secret),
        "encrypted_bytes": len(encrypted),
        "capacity_bytes": cap,
        "quality": quality,
    }


@app.post("/api/extract")
async def extract(
    stego: UploadFile = File(...),
    password: str = Form(...),
    decompress: bool = Form(True),
):
    try:
        adapter, media_type = adapter_for_extension(stego.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    ext = stego.filename.rsplit(".", 1)[-1].lower()
    tmp = UPLOADS / f"{uuid.uuid4().hex}.{ext}"
    tmp.write_bytes(await stego.read())

    try:
        encrypted = adapter.decode(str(tmp), password)
        raw = decrypt_payload(encrypted, password)
        result = zlib.decompress(raw) if decompress else raw
    except Exception as e:
        raise HTTPException(400, f"Extraction failed: {e}")
    finally:
        tmp.unlink(missing_ok=True)

    out = OUTPUTS / f"recovered_{uuid.uuid4().hex}.bin"
    out.write_bytes(result)
    return {
        "download_id": out.name,
        "media_type": media_type,
        "size": len(result),
    }


@app.get("/api/download/{download_id}")
def download(download_id: str):
    # prevent path traversal
    safe = Path(download_id).name
    path = OUTPUTS / safe
    if not path.is_file():
        raise HTTPException(404, "File not found or expired.")
    return FileResponse(path, filename=safe)