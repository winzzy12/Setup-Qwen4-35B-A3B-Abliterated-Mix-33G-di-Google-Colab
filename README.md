import pypandoc, os, textwrap

md = r"""# Setup Qwen4-35B-A3B Abliterated Mix-33G di Google Colab

Panduan instalasi dan menjalankan model **Qwen4-35B-A3B-abliterated-Mix-33G.gguf** menggunakan `llama.cpp` dengan CUDA, context 256K, API OpenAI-compatible pada port `8081`, dan Cloudflare Quick Tunnel.

## 1. Target konfigurasi

| Komponen | Konfigurasi |
|---|---|
| Model | Qwen4-35B-A3B Abliterated Mix-33G |
| Repository | `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` |
| File | `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` |
| Format | GGUF mixed quantization |
| GPU | NVIDIA GPU Colab, sesi pengguna sebelumnya memiliki 96 GB VRAM |
| Runtime | llama.cpp + CUDA |
| Context | 262144 (256K) |
| GPU offload | 99 layers |
| Parallel slots | 1 |
| Flash Attention | ON |
| API host | `127.0.0.1` |
| API port | `8081` |
| Public access | Cloudflare Quick Tunnel |
| API protocol | OpenAI-compatible |

> **Penting:** tipe GPU dan VRAM Colab dapat berubah ketika runtime dibuat ulang. Selalu jalankan `nvidia-smi` untuk memeriksa GPU aktual. Context 256K harus diverifikasi dari log startup dan pengujian; kapasitas native model bukan jaminan bahwa setiap konfigurasi dapat dimuat pada semua GPU.

---

## 2. Pilih GPU runtime

Di Google Colab:

1. Buka **Runtime → Change runtime type**.
2. Pilih runtime GPU yang sesuai.
3. Jalankan pemeriksaan GPU:

```bash
!nvidia-smi
!nvcc --version
```

Pastikan GPU CUDA terdeteksi sebelum melanjutkan.

---

## 3. Install dependensi

```bash
!apt-get update -qq
!apt-get install -y -qq build-essential cmake ninja-build git wget curl
!pip install -U huggingface_hub requests
```

---

## 4. Build llama.cpp dengan CUDA

Build versi terbaru dari repository resmi llama.cpp:

```bash
%cd /content
!git clone https://github.com/ggml-org/llama.cpp

%cd /content/llama.cpp

!cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -G Ninja

!cmake --build build -j 8 --target llama-server
```

Periksa binary dan versi:

```bash
!/content/llama.cpp/build/bin/llama-server --version
```

Catatan:
- Pastikan build berhasil dengan dukungan CUDA.
- Build yang digunakan pada sesi sebelumnya melaporkan `1.2.0-dev (build 13534, commit f81a5a79b)`.
- Jika build baru gagal karena arsitektur CUDA, periksa compute capability GPU aktual dan sesuaikan `CMAKE_CUDA_ARCHITECTURES` dengan dukungan CUDA/toolkit yang terpasang.
- Jangan downgrade build yang sudah terbukti dapat memuat arsitektur model ini tanpa alasan.

---

## 5. Login ke Hugging Face

Repository model gated. Akun Hugging Face yang digunakan harus sudah memperoleh akses.

Buat **Read token** melalui:

https://huggingface.co/settings/tokens

Login di Colab:

```python
from huggingface_hub import login
from getpass import getpass

HF_TOKEN = getpass("Masukkan Hugging Face Read Token: ")
login(token=HF_TOKEN)

print("Hugging Face authentication successful")
```

Jangan menaruh token di notebook publik atau membagikannya.

Uji akses repository:

```python
from huggingface_hub import HfApi

api = HfApi()
info = api.model_info(
    "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
    token=HF_TOKEN
)

print("ACCESS GRANTED:", info.id)
```

Jika muncul `401` atau `403`, periksa apakah token berasal dari akun yang telah diberi akses dan memiliki izin membaca repository.

Login 2 :
```
!pip install -U huggingface_hub
```
```
from huggingface_hub import login

login()
```
```
from huggingface_hub import HfApi

api = HfApi()

info = api.model_info(
    "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
)

print("ACCESS GRANTED")
print("Repository:", info.id)
```

---

## 6. Download model GGUF

```python
from huggingface_hub import hf_hub_download
import os

REPO_ID = "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
FILENAME = "Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
MODEL_DIR = "/content/qwen4-gguf"

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    token=HF_TOKEN,
    local_dir=MODEL_DIR
)

size_gb = os.path.getsize(MODEL_PATH) / (1024 ** 3)

print("Download complete")
print("Model path:", MODEL_PATH)
print(f"File size: {size_gb:.2f} GB")
```

Verifikasi file:

```python
assert os.path.isfile(MODEL_PATH), "Model file not found"
assert os.path.getsize(MODEL_PATH) > 30 * 1024**3, "File may be incomplete"

print("Model file verified")
```

File sekitar 33 GB. Simpan model di storage lokal runtime (`/content`) untuk penggunaan mmap. Jika model disimpan di Google Drive agar tidak perlu download ulang, salin dahulu ke `/content` sebelum menjalankan server.

---

## 7. Buat API key

```python
import secrets

API_KEY = secrets.token_urlsafe(32)
print("API KEY:", API_KEY)
```

Simpan API key secara aman. API key ini akan dipakai untuk autentikasi request ke server.

Jika ingin memakai API key tetap setelah runtime reset, simpan sendiri di tempat aman dan isi kembali variabel `API_KEY` saat runtime baru. Jangan menyimpan key di notebook publik.

---

## 8. Jalankan llama-server dengan context 256K

Pastikan `MODEL_PATH` dan `API_KEY` sudah tersedia dari langkah sebelumnya.

```python
import subprocess
import os

LLAMA_SERVER = "/content/llama.cpp/build/bin/llama-server"
SERVER_LOG_PATH = "/content/llama-server.log"

SERVER_LOG = open(SERVER_LOG_PATH, "w")

server_cmd = [
    LLAMA_SERVER,

    "-m", MODEL_PATH,

    # GPU
    "-ngl", "99",

    # Context
    "-c", "262144",
    "-np", "1",

    # Model loading / n-gram table placement
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "-ot", "per_layer_token_embd=CPU",

    # Performance
    "-fa", "on",

    # Chat template
    "--jinja",

    # Sampling
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "20",
    "--min-p", "0.0",
    "--presence-penalty", "1.0",

    # Model alias
    "--alias", "qwen4-35b-a3b-abliterated",

    # API
    "--host", "127.0.0.1",
    "--port", "8081",
    "--api-key", API_KEY
]

server = subprocess.Popen(
    server_cmd,
    stdout=SERVER_LOG,
    stderr=subprocess.STDOUT
)

print("Qwen4 server starting")
print("PID:", server.pid)
print("Context: 262144")
print("Port: 8081")
```

**Catatan:** opsi `--load-mode`, `--lazy-mode`, dan `-ot` mengikuti konfigurasi serving yang digunakan untuk model ini. Jika versi llama.cpp yang dipakai menolak salah satu opsi, periksa `llama-server --help` dan dokumentasi model sebelum menghapus atau mengubah opsi tersebut.

### 8.1 Tunggu sampai server siap

```python
import requests
import time

LOCAL_URL = "http://127.0.0.1:8081"
ready = False

for i in range(180):
    if server.poll() is not None:
        print("SERVER EXITED")
        break

    try:
        response = requests.get(
            LOCAL_URL + "/health",
            timeout=5
        )

        if response.status_code == 200:
            ready = True
            print("MODEL READY")
            break

    except requests.RequestException:
        pass

    time.sleep(5)

if not ready:
    print(open(SERVER_LOG_PATH).read()[-10000:])
```

### 8.2 Verifikasi context dan GPU

```bash
!nvidia-smi
```

```python
print(open("/content/llama-server.log").read()[-10000:])
```

Periksa log untuk memastikan:
- Arsitektur model dikenali.
- Model berhasil dimuat.
- Context yang dialokasikan adalah `262144`.
- Tidak ada error CUDA atau out-of-memory.
- Penempatan tensor/embedding sesuai konfigurasi yang dimaksud.

Jangan menganggap context 256K aktif hanya karena argumen `-c 262144` diberikan. Konfirmasi dari log server.

---

## 9. Install Cloudflare Tunnel

```bash
!wget -q \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb \
  -O /content/cloudflared.deb

!dpkg -i /content/cloudflared.deb
!cloudflared --version
```

---

## 10. Jalankan Cloudflare Quick Tunnel

Pastikan model sudah siap pada `127.0.0.1:8081`.

```python
import subprocess
import time
import re

TUNNEL_LOG_PATH = "/content/cloudflared.log"
TUNNEL_LOG = open(TUNNEL_LOG_PATH, "w")

tunnel = subprocess.Popen(
    [
        "cloudflared",
        "tunnel",
        "--url", "http://127.0.0.1:8081",
        "--no-autoupdate"
    ],
    stdout=TUNNEL_LOG,
    stderr=subprocess.STDOUT
)

print("Cloudflare Tunnel starting...")

PUBLIC_URL = None

for i in range(30):
    time.sleep(2)

    logs = open(TUNNEL_LOG_PATH).read()

    match = re.search(
        r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com",
        logs
    )

    if match:
        PUBLIC_URL = match.group(0)
        break

if PUBLIC_URL:
    BASE_URL = PUBLIC_URL + "/v1"
    print("Tunnel connected")
    print("Public URL:", PUBLIC_URL)
    print("Base URL:", BASE_URL)
else:
    print("Tunnel URL not found")
    print(open(TUNNEL_LOG_PATH).read()[-5000:])
```

Cloudflare Quick Tunnel menghasilkan URL acak. Jika tunnel dihentikan atau runtime reset, URL dapat berubah. Tunnel tidak perlu dibuat ulang selama proses `cloudflared` masih berjalan dan koneksi tetap aktif.

---

## 11. Tes API lokal dan publik

### 11.1 Tes endpoint models melalui localhost

```python
import requests

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

response = requests.get(
    "http://127.0.0.1:8081/v1/models",
    headers=headers,
    timeout=60
)

print("Status:", response.status_code)
print(response.text)
```

### 11.2 Tes inference melalui Cloudflare

```python
payload = {
    "model": "qwen4-35b-a3b-abliterated",
    "messages": [
        {
            "role": "user",
            "content": "Explain how to perform a structured security assessment of a web application."
        }
    ],
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 1024,
    "stream": False
}

response = requests.post(
    BASE_URL + "/chat/completions",
    headers=headers,
    json=payload,
    timeout=600
)

print("HTTP:", response.status_code)

if response.ok:
    result = response.json()
    print(result["choices"][0]["message"]["content"])
    print("Usage:", result.get("usage"))
else:
    print(response.text)
```

---

## 12. Konfigurasi untuk Hermes Agent

Gunakan konfigurasi OpenAI-compatible:

| Field | Value |
|---|---|
| Base URL | `https://YOUR-TUNNEL.trycloudflare.com/v1` |
| API Key | Nilai `API_KEY` |
| Model ID | `qwen4-35b-a3b-abliterated` |
| Context | `262144` |

Ganti URL placeholder dengan nilai `BASE_URL` yang benar dari cell Cloudflare.

Contoh environment:

```bash
OPENAI_BASE_URL=https://YOUR-TUNNEL.trycloudflare.com/v1
OPENAI_API_KEY=YOUR_API_KEY
```

Nama variabel environment dapat berbeda sesuai provider OpenAI-compatible yang dikonfigurasi di Hermes.

---

## 13. Optimasi MTP (opsional)

Setelah baseline berhasil dan stabil, MTP dapat diuji dengan menghentikan server:

```python
server.terminate()
server.wait(timeout=30)
```

Tambahkan opsi berikut ke `server_cmd` sebelum menjalankan server kembali:

```python
"--spec-type", "draft-mtp",
"--spec-draft-n-max", "2",
```

MTP merupakan optimasi decoding. Uji hasilnya dengan prompt dan panjang output yang sama, lalu bandingkan tokens/sec dan stabilitas. Jika startup gagal atau opsi tidak dikenali, periksa `llama-server --help` dan dukungan build yang digunakan.

### KV cache quantization (opsional)

Jika ingin mengurangi penggunaan VRAM, uji opsi berikut pada konfigurasi server:

```python
"-ctk", "q8_0",
"-ctv", "q8_0",
```

Tambahkan setelah `"-fa", "on"`. Pastikan tipe cache didukung oleh build dan bandingkan kualitas/performa dengan baseline. Jangan mengaktifkan beberapa optimasi sekaligus sebelum baseline berhasil.

---

## 14. Monitoring

### GPU

```bash
!nvidia-smi
```

Pantau berkala:

```bash
!nvidia-smi -l 2
```

### Log llama-server

```python
print(open("/content/llama-server.log").read()[-10000:])
```

Atau:

```bash
!tail -f /content/llama-server.log
```

### Log Cloudflare

```bash
!tail -f /content/cloudflared.log
```

---

## 15. Troubleshooting

### A. Hugging Face Access Denied

Pesan:

```text
Error: Access denied. This repository requires approval.
```

Solusi:
1. Pastikan akun Hugging Face sudah memperoleh akses gated repository.
2. Pastikan token berasal dari akun yang sama.
3. Gunakan token dengan izin membaca repository.
4. Login ulang menggunakan `huggingface_hub.login()`.
5. Tes `HfApi().model_info(...)` sebelum download.

### B. Model tidak ditemukan

Periksa:

```python
import os
print(MODEL_PATH)
print(os.path.exists(MODEL_PATH))
```

Pastikan path menunjuk ke file GGUF lengkap.

### C. Server tidak siap

Periksa:

```python
print(open("/content/llama-server.log").read()[-12000:])
```

Periksa juga proses:

```bash
!ps aux | grep llama-server
```

### D. Port 8081 sudah digunakan

Periksa:

```bash
!lsof -i :8081
```

Hentikan proses server lama dengan benar sebelum menjalankan instance baru.

### E. Cloudflare URL tidak muncul

Periksa:

```python
print(open("/content/cloudflared.log").read()[-8000:])
```

Pastikan server lokal sudah aktif dan proses `cloudflared` masih berjalan.

### F. CUDA Out of Memory

1. Periksa penggunaan VRAM dengan `nvidia-smi`.
2. Pastikan tidak ada server lama yang masih aktif.
3. Periksa log alokasi KV cache dan context.
4. Uji KV cache Q8_0 jika build mendukungnya.
5. Jangan mengurangi context sebelum memeriksa sumber penggunaan VRAM.

---

## 16. Apa yang harus diulang setelah Colab reset?

| Komponen | Setelah runtime reset |
|---|---|
| Install dependencies | Ulangi |
| Build llama.cpp | Ulangi jika filesystem hilang |
| Hugging Face login | Ulangi |
| Download model | Ulangi jika file tidak persisten |
| API key | Isi kembali atau buat baru |
| Start llama-server | Ulangi |
| Cloudflare Tunnel | Ulangi |
| Base URL | Periksa URL tunnel baru |

Untuk menghindari download model ulang, simpan salinan model di Google Drive atau storage persisten. Sebelum menjalankan server, salin model ke `/content` agar mmap bekerja dari storage lokal runtime.

---

## 17. Checklist setup

- [ ] GPU Colab terdeteksi.
- [ ] Dependensi terinstal.
- [ ] llama.cpp CUDA berhasil dibangun.
- [ ] Hugging Face login berhasil.
- [ ] Akses repository terverifikasi.
- [ ] File Mix-33G selesai diunduh.
- [ ] API key dibuat.
- [ ] llama-server berjalan pada port 8081.
- [ ] Context 262144 terkonfirmasi di log.
- [ ] Tidak ada CUDA OOM.
- [ ] Cloudflare Tunnel aktif.
- [ ] Endpoint `/v1/models` berhasil.
- [ ] Chat completion berhasil melalui tunnel.
- [ ] Hermes berhasil terhubung.

## 18. Referensi

- Model: https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF
- File GGUF: https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF/blob/main/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
- llama.cpp: https://github.com/ggml-org/llama.cpp
- Hugging Face tokens: https://huggingface.co/settings/tokens
- Cloudflare Quick Tunnels: https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/

---

**Selesai.** Jika semua langkah berhasil, model Qwen4-35B-A3B Abliterated Mix-33G dapat diakses melalui API OpenAI-compatible pada port `8081` dan URL publik Cloudflare Tunnel.
"""

out = "/mnt/data/Qwen4-35B-A3B-Colab-Setup-256K.md"
pypandoc.convert_text(md, "md", format="md", outputfile=out, extra_args=["--standalone"])
print(out, os.path.getsize(out))
