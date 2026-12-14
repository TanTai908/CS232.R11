async function postForm(url, form) {
  const fd = new FormData(form);
  const res = await fetch(url, { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

function fmtBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1024 ** 2) return (n / 1024).toFixed(1) + " KB";
  if (n < 1024 ** 3) return (n / 1024 ** 2).toFixed(2) + " MB";
  return (n / 1024 ** 3).toFixed(2) + " GB";
}

// ---------- capacity preview on cover select ----------
document.querySelector('input[name="cover"]').addEventListener("change", async (e) => {
  const hint = document.getElementById("capacity-hint");
  const file = e.target.files[0];
  if (!file) return;
  hint.textContent = "Analyzing…";
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/capacity", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    hint.textContent = `Max payload: ${fmtBytes(data.capacity_bytes)} (${data.media_type})`;
  } catch (err) {
    hint.innerHTML = `<span class="error">${err.message}</span>`;
  }
});

// ---------- hide ----------
document.getElementById("hide-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("hide-result");
  out.innerHTML = "Embedding… (video may take a while)";
  try {
    const data = await postForm("/api/hide", e.target);
    out.innerHTML = `
      ✅ Hidden! <a href="/api/download/${data.download_id}" download>Download stego file</a><br>
      Media: ${data.media_type} |
      Payload: ${fmtBytes(data.payload_bytes)} →
      Encrypted: ${fmtBytes(data.encrypted_bytes)}<br>
      Capacity: ${fmtBytes(data.capacity_bytes)}<br>
      ${Object.entries(data.quality).map(([k, v]) =>
          `${k.toUpperCase()}: ${typeof v === "number" ? v.toFixed(2) : v}`
        ).join(" | ")}
    `;
  } catch (err) {
    out.innerHTML = `<span class="error">${err.message}</span>`;
  }
});

// ---------- extract ----------
document.getElementById("extract-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("extract-result");
  out.textContent = "Extracting…";
  try {
    const data = await postForm("/api/extract", e.target);
    out.innerHTML = `
      ✅ Extracted ${fmtBytes(data.size)} —
      <a href="/api/download/${data.download_id}" download>Download file</a>
    `;
  } catch (err) {
    out.innerHTML = `<span class="error">${err.message}</span>`;
  }
});