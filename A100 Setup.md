1.
```
!apt-get update -qq
!apt-get install -y -qq git cmake build-essential ninja-build libcurl4-openssl-dev

!pip install -U huggingface_hub
```
```
%cd /content

!git clone https://github.com/ggml-org/llama.cpp
%cd /content/llama.cpp

!git checkout b12973

!cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_BUILD_TYPE=Release

!cmake --build build \
  --config Release \
  -j 4 \
  --target llama-server llama-cli
```
```
!ls -lh /content/llama.cpp/build/bin/llama-server
!nvidia-smi
```
2.
```
!pip install -q --force-reinstall \
  "fsspec[http]>=2023.1.0,<=2026.6.0" \
  "huggingface_hub>=1.0,<2.0"
  ```
3. 
```
!/content/llama.cpp/build/bin/llama-server --version
```
4.
```
!pip install -U huggingface_hub
```
5.
```
from huggingface_hub import login

login()
```
6.
```
!mkdir -p /content/models/qwen4

!hf download \
  orcarouter/Qwen4-35B-A3B-abliterated-GGUF \
  Qwen4-35B-A3B-abliterated-Mix-33G.gguf \
  --local-dir /content/models/qwen4
  ```
  ```
  !ls -lh /content/models/qwen4/
  ```
  7.
  ```
  import subprocess
import time
import requests
import os

MODEL = "/content/models/qwen4/Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
SERVER = "/content/llama.cpp/build/bin/llama-server"

API_KEY = "qwen4-colab-2026-change-this"

command = [
    SERVER,
    "-m", MODEL,
    "--alias", "Qwen4-35B-A3B-abliterated-Mix-33G",
    "-ngl", "99",
    "-c", "262144",
    "-b", "2048",
    "-ub", "512",
    "-np", "1",
    "-fa", "on",
    "--cache-type-k", "f16",
    "--cache-type-v", "f16",
    "--jinja",
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "-ot", "per_layer_token_embd=CPU",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "20",
    "--min-p", "0.0",
    "--host", "0.0.0.0",
    "--port", "8081",
    "--api-key", API_KEY
]

log = open("/content/llama-server.log", "w")

process = subprocess.Popen(
    command,
    stdout=log,
    stderr=subprocess.STDOUT,
    start_new_session=True
)

print("Server PID:", process.pid)
print("Waiting for model initialization...")
```
8.
```
import time
import requests

for i in range(120):
    if process.poll() is not None:
        print("SERVER EXITED")
        break

    try:
        r = requests.get(
            "http://127.0.0.1:8081/health",
            timeout=5
        )

        if r.status_code == 200:
            print("MODEL READY")
            print(r.text)
            break

    except requests.RequestException:
        pass

    time.sleep(5)
else:
    print("Server belum ready setelah 10 menit")

!tail -n 60 /content/llama-server.log
```
9.
```
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
  -O /usr/local/bin/cloudflared

!chmod +x /usr/local/bin/cloudflared

!cloudflared --version
```
```
import subprocess
import time
import re

tunnel_log = open("/content/cloudflared.log", "w")

tunnel = subprocess.Popen(
    [
        "cloudflared",
        "tunnel",
        "--url", "http://127.0.0.1:8081",
        "--no-autoupdate"
    ],
    stdout=tunnel_log,
    stderr=subprocess.STDOUT,
    start_new_session=True
)

print("Cloudflare PID:", tunnel.pid)
```
```
import time
import re

TUNNEL_URL = None

for i in range(60):
    with open("/content/cloudflared.log", "r") as f:
        logs = f.read()

    match = re.search(
        r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
        logs
    )

    if match:
        TUNNEL_URL = match.group(0)
        break

    time.sleep(2)

if TUNNEL_URL:
    print("CLOUDFLARE URL:", TUNNEL_URL)
    print("API BASE URL:", TUNNEL_URL + "/v1")
else:
    print("Tunnel belum mendapatkan URL")
    print(logs[-3000:])
```
10.
```
import requests

BASE_URL = "http://127.0.0.1:8081"
API_KEY = "qwen4-colab-2026-change-this"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

try:
    r = requests.get(
        f"{BASE_URL}/v1/models",
        headers=headers,
        timeout=15
    )

    print("HTTP Status:", r.status_code)

    if r.status_code == 200:
        print("API KEY: VALID")
        print("MODEL:", r.json())
    elif r.status_code == 401:
        print("API KEY: INVALID / UNAUTHORIZED")
    else:
        print("Response:", r.text)

except Exception as e:
    print("Connection error:", str(e))
```
```
print("API KEY:", API_KEY)
```

Stop
```
process.terminate()
process.wait()
```

Cek context
 ```
 import requests

r = requests.get(
    "http://127.0.0.1:8081/slots",
    headers={"Authorization": f"Bearer {API_KEY}"}
)

data = r.json()

for slot in data:
    print(f"Context      : {slot.get('n_ctx', 'N/A'):,}")
    print(f"Prompt Tokens: {slot.get('n_prompt_tokens', 0):,}")
```
    
