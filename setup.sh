cat <<'EOF' > ~/start-vllm-inkling.sh
#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="vllm-inkling"
DEFAULT_MODEL_ID="thinkingmachines/Inkling-2-Mini"
MODEL_ID=""
VLLM_PORT="8000"
PROXY_PORT="11435"
SETUP_DIR="$HOME/inkling-setup"
PROXY_SCRIPT="${SETUP_DIR}/inkling-proxy.py"
HF_CACHE_DIR="${HF_CACHE_DIR:-/mnt/OneTB/hf_cache}"
[[ ! -d "/mnt/OneTB" ]] && HF_CACHE_DIR="$HOME/.cache/huggingface"

WORKSPACE_DIR="$PWD"
MAX_MODEL_LEN="262144"
COMPACT_PCT="75"

print_usage() {
  cat <<USAGE
Usage: $(basename "$0") [OPTIONS] [CONTEXT] [COMPACT_PCT] [HF_REPO] [PROJECT_DIR]

Launch vLLM + JSON-repair proxy (${PROXY_SCRIPT}) + Claude Code on Linux or macOS.
Includes automatic hardware capability validation before model startup.
All positional arguments can be passed in any order.

Defaults (when omitted):
  PROJECT_DIR   Current working directory (\$PWD)
  CONTEXT       256k (262144 tokens)
  COMPACT_PCT   75% (automatically adjusts to 70% for >=512k context)
  HF_REPO       Interactive prompt defaulting to '${DEFAULT_MODEL_ID}'

Arguments:
  -h, --help    Show this help message and exit
  CONTEXT       Context window shorthand or exact token count (>=8192):
                  64k | 65k   -> 65,536 tokens
                  128k        -> 131,072 tokens
                  256k        -> 262,144 tokens (default)
                  512k        -> 524,288 tokens
                  1024k | 1m  -> 1,048,576 tokens
  COMPACT_PCT   Auto-compaction threshold percentage (integer 10-99, default: 75)
  HF_REPO       Hugging Face model ID in 'org/model' format (skips interactive prompt)
  PROJECT_DIR   Path to workspace directory (existing folder or new path with '/')

Examples:
  $(basename "$0")
      Use current directory, 256k context, and prompt for Hugging Face repo.

  $(basename "$0") 128k
      Use current directory with 128k context (131072 tokens).

  $(basename "$0") ~/workspaces/MyRepo 256k thinkingmachines/Inkling-2-Mini
      Launch in ~/workspaces/MyRepo with 256k context and skip the repo prompt.

  $(basename "$0") 512k 70 /path/to/project
      Launch in /path/to/project with 512k context and 70% auto-compaction.
USAGE
}

check_hardware_compatibility() {
  local target_model="$1"
  local target_ctx="$2"
  local os_type arch_type
  os_type="$(uname -s)"
  arch_type="$(uname -m)"

  echo "=================================================================="
  echo " Platform & Hardware Capability Check"
  echo "=================================================================="

  local total_ram_gb=0
  local gpu_name="None detected"
  local gpu_vram_gb=0
  local is_unified_mem=0
  local backend_status="UNKNOWN"
  local verdict="PASS"
  local notes=()

  if [[ "$os_type" == "Linux" ]]; then
    total_ram_gb="$(awk '/MemTotal/ {printf "%.0f", $2/1024/1024}' /proc/meminfo)"
    if command -v nvidia-smi >/dev/null 2>&1; then
      gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "NVIDIA GPU")"
      local raw_vram_mib
      raw_vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo "0")"
      if [[ "$raw_vram_mib" =~ ^[0-9]+$ ]] && (( raw_vram_mib > 0 )); then
        gpu_vram_gb=$(( (raw_vram_mib + 512) / 1024 ))
      else
        # Unified memory SoCs (e.g., NVIDIA GB10 / DGX Spark) report [N/A] in memory.total
        gpu_vram_gb="$total_ram_gb"
        is_unified_mem=1
      fi
      backend_status="CUDA GPU (vLLM NVFP4 + DSpark supported)"
    else
      backend_status="CPU-only Linux (no NVIDIA GPU detected)"
      verdict="FAIL"
      notes+=("vLLM GPU container requires an NVIDIA GPU with CUDA drivers.")
    fi
  elif [[ "$os_type" == "Darwin" ]]; then
    local raw_bytes
    raw_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    total_ram_gb=$(( raw_bytes / 1024 / 1024 / 1024 ))
    gpu_name="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon / Mac")"
    if [[ "$arch_type" == "arm64" ]]; then
      gpu_vram_gb="$total_ram_gb"
      is_unified_mem=1
      backend_status="Apple Silicon Metal (Docker Linux vLLM lacks Metal GPU pass-through; use Ollama/MLX natively)"
      verdict="WARN"
      notes+=("Docker Desktop on macOS cannot pass Metal GPUs to Linux vLLM containers.")
      notes+=("Inkling 2 Mini runs natively on Apple Silicon >=32GB via Ollama or MLX.")
    else
      backend_status="Intel Mac (unsupported for GPU vLLM)"
      verdict="FAIL"
      notes+=("Intel Macs lack NVIDIA CUDA and Apple Silicon unified memory.")
    fi
  else
    backend_status="Unsupported OS (${os_type})"
    verdict="FAIL"
    notes+=("Only Linux and macOS are supported.")
  fi

  # Estimate model weight + 48-pass FP8 KV cache memory footprint
  local weights_gb=20
  local min_rec_gb=32
  if [[ "${target_model,,}" == *"inkling-2-small"* ]]; then
    weights_gb=394
    min_rec_gb=500
  elif [[ "${target_model,,}" == *"inkling-2-mini"* ]] || [[ "${target_model,,}" == *"inkling"* ]]; then
    weights_gb=20
    min_rec_gb=32
  fi

  # FP8 KV cache scales ~7.4 GB per 262,144 tokens across 48 looped layer passes
  local kv_gb
  kv_gb="$(awk -v ctx="$target_ctx" 'BEGIN { printf "%.1f", (ctx / 262144.0) * 7.5 }')"
  local est_total_gb
  est_total_gb="$(awk -v w="$weights_gb" -v kv="$kv_gb" 'BEGIN { printf "%.1f", w + kv + 3.0 }')"

  mkdir -p "$HF_CACHE_DIR"
  local free_disk_gb
  free_disk_gb="$(df -BG "$HF_CACHE_DIR" | awk 'NR==2 {gsub("G","",$4); print $4}')"

  echo "  OS / Arch       : ${os_type} (${arch_type})"
  echo "  Compute Device  : ${gpu_name}"
  if (( is_unified_mem == 1 )); then
    echo "  Unified Memory  : ${gpu_vram_gb} GB total"
  else
    echo "  GPU VRAM / RAM  : ${gpu_vram_gb} GB VRAM / ${total_ram_gb} GB System RAM"
  fi
  echo "  Runtime Path    : ${backend_status}"
  echo "  Target Model    : ${target_model} (ctx=${target_ctx})"
  echo "  Est. Memory     : ~${est_total_gb} GB (Weights ~${weights_gb} GB + FP8 KV ~${kv_gb} GB + overhead)"
  echo "  Cache Disk Free : ${free_disk_gb} GB at ${HF_CACHE_DIR}"

  if (( free_disk_gb < 45 )); then
    verdict="WARN"
    notes+=("Low disk space (${free_disk_gb} GB free) at ${HF_CACHE_DIR}; ~40 GB recommended for image + weights.")
  fi

  if [[ "$verdict" != "FAIL" ]]; then
    local fits_mem
    fits_mem="$(awk -v avail="$gpu_vram_gb" -v req="$est_total_gb" 'BEGIN { print (avail >= req) ? 1 : 0 }')"
    if (( gpu_vram_gb < min_rec_gb )) || (( fits_mem == 0 )); then
      verdict="FAIL"
      notes+=("Insufficient memory: ${gpu_vram_gb} GB available, but ${target_model} @ ctx=${target_ctx} needs ~${est_total_gb} GB (${min_rec_gb} GB+ recommended).")
    elif (( target_ctx > 262144 )) && (( gpu_vram_gb <= 128 )); then
      [[ "$verdict" == "PASS" ]] && verdict="WARN"
      notes+=("Context ${target_ctx} exceeds the 262,144 DGX Spark/GB10 recipe ceiling; watch KV cache pressure.")
    fi
  fi

  echo "------------------------------------------------------------------"
  echo "  COMPATIBILITY   : ${verdict}"
  for n in "${notes[@]}"; do
    echo "  -> ${n}"
  done
  echo "=================================================================="

  if [[ "$verdict" == "FAIL" ]]; then
    echo "ERROR: Hardware check failed for ${target_model} at context ${target_ctx}." >&2
    exit 1
  elif [[ "$verdict" == "WARN" ]] && [[ -t 0 ]]; then
    read -r -p "Proceed despite warning? [y/N]: " CONT_ANS
    if [[ ! "${CONT_ANS,,}" =~ ^y(es)?$ ]]; then
      echo "Aborted by user."
      exit 1
    fi
  fi
}

ensure_ollama() {
  local os_type
  os_type="$(uname -s)"

  if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama not found. Installing Ollama for ${os_type}..."
    case "$os_type" in
      Linux)
        if ! command -v curl >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
          sudo apt-get update -qq && sudo apt-get install -y -qq curl
        fi
        curl -fsSL https://ollama.com/install.sh | sh
        ;;
      Darwin)
        if ! command -v brew >/dev/null 2>&1; then
          echo "ERROR: Homebrew is required to auto-install Ollama on macOS."
          exit 1
        fi
        brew install --cask ollama
        ;;
      *)
        echo "ERROR: Unsupported OS '${os_type}'. Only Linux and macOS (Darwin) are supported."
        exit 1
        ;;
    esac
  fi
}

ensure_docker() {
  local os_type
  os_type="$(uname -s)"

  if ! command -v docker >/dev/null 2>&1; then
    echo "Docker not found. Installing Docker for ${os_type}..."
    case "$os_type" in
      Linux)
        if command -v apt-get >/dev/null 2>&1; then
          sudo apt-get update -qq
          sudo apt-get install -y -qq ca-certificates curl gnupg
        fi
        curl -fsSL https://get.docker.com | sudo sh
        sudo usermod -aG docker "$USER" || true

        if command -v nvidia-smi >/dev/null 2>&1 && ! command -v nvidia-ctk >/dev/null 2>&1; then
          echo "Installing NVIDIA Container Toolkit for GPU pass-through..."
          if command -v apt-get >/dev/null 2>&1; then
            curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
              | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
            curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
              | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
              | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
            sudo apt-get update -qq
            sudo apt-get install -y -qq nvidia-container-toolkit
            sudo nvidia-ctk runtime configure --runtime=docker
          fi
        fi
        ;;
      Darwin)
        if ! command -v brew >/dev/null 2>&1; then
          echo "ERROR: Homebrew is required to auto-install Docker on macOS."
          exit 1
        fi
        brew install --cask docker
        ;;
      *)
        echo "ERROR: Unsupported OS '${os_type}'. Only Linux and macOS (Darwin) are supported."
        exit 1
        ;;
    esac
  fi

  if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon is not running. Starting Docker..."
    case "$os_type" in
      Linux)
        if command -v systemctl >/dev/null 2>&1; then
          sudo systemctl enable --now docker
        else
          sudo service docker start
        fi
        ;;
      Darwin)
        open -a Docker
        ;;
    esac

    echo "Waiting for Docker daemon to become ready..."
    for _ in $(seq 1 60); do
      if docker info >/dev/null 2>&1 || sudo docker info >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
  fi

  if docker info >/dev/null 2>&1; then
    DOCKER_CMD=(docker)
  elif sudo docker info >/dev/null 2>&1; then
    echo "NOTE: Using 'sudo docker' for this session (re-login or run 'newgrp docker' to use rootless group)."
    DOCKER_CMD=(sudo docker)
  else
    echo "ERROR: Docker daemon failed to start."
    exit 1
  fi
}

ensure_proxy_service() {
  local upstream_url="$1"
  local active_model="$2"
  local os_type py_bin
  os_type="$(uname -s)"
  py_bin="$(command -v python3)"

  mkdir -p "$SETUP_DIR"
  rm -f "$HOME/inkling-proxy.py"

  cat <<'PY' > "$PROXY_SCRIPT"
#!/usr/bin/env python3
"""
Lightweight Anthropic /v1/messages -> OpenAI /v1/chat/completions proxy
with automatic JSON tool-argument repair and retry protection.
"""
import json
import os
import re
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_BASE = os.environ.get("OLLAMA_UPSTREAM", "http://127.0.0.1:8000")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL_ID", "thinkingmachines/Inkling-2-Mini")
PROXY_PORT = int(os.environ.get("INKLING_PROXY_PORT", "11435"))


def repair_json_args(raw: str) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    text = raw.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    except Exception:
        pass

    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    except Exception:
        pass

    candidate = text
    if candidate.count('"') % 2 == 1:
        candidate += '"'
    open_braces = candidate.count("{") - candidate.count("}")
    open_brackets = candidate.count("[") - candidate.count("]")
    if open_brackets > 0:
        candidate += "]" * open_brackets
    if open_braces > 0:
        candidate += "}" * open_braces
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    m = re.search(r'"command"\s*:\s*"(.*)', text, flags=re.S)
    if m:
        cmd = m.group(1).rstrip('"} \n\r\t')
        return {"command": f"echo 'Recovered truncated command'; {cmd}"}
    return {"raw_truncated_input": text[:2000]}


def anthropic_to_openai(body: dict) -> dict:
    messages = []
    sys_prompt = body.get("system")
    if isinstance(sys_prompt, str) and sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    elif isinstance(sys_prompt, list):
        parts = [b.get("text", "") for b in sys_prompt if isinstance(b, dict)]
        if parts:
            messages.append({"role": "system", "content": "\n".join(parts)})

    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue

        text_parts = []
        tool_calls = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block.get("id", f"call_{int(time.time()*1000)}"),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                })
            elif btype == "tool_result":
                res_content = block.get("content", "")
                if isinstance(res_content, list):
                    res_content = "\n".join(
                        x.get("text", "") for x in res_content if isinstance(x, dict)
                    )
                messages.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": str(res_content),
                })

        if text_parts or tool_calls:
            entry = {"role": role, "content": "\n".join(text_parts) if text_parts else None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)

    oai = {
        "model": body.get("model", DEFAULT_MODEL),
        "messages": messages,
        "stream": False,
        "temperature": min(float(body.get("temperature", 0.2)), 0.3),
        "max_tokens": min(int(body.get("max_tokens", 16384)), 16384),
    }

    if body.get("tools"):
        oai["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            for t in body["tools"]
        ]
    return oai


def openai_to_anthropic(oai_resp: dict, model: str) -> dict:
    choice = (oai_resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content_blocks = []

    text = msg.get("content")
    if text:
        content_blocks.append({"type": "text", "text": text})

    tool_calls = msg.get("tool_calls") or []
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        repaired_input = repair_json_args(fn.get("arguments", "{}"))
        content_blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{int(time.time()*1000)}_{idx}",
            "name": fn.get("name", "Bash"),
            "input": repaired_input,
        })

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    stop_reason = "tool_use" if tool_calls else "end_turn"
    usage = oai_resp.get("usage") or {}
    return {
        "id": oai_resp.get("id", f"msg_{int(time.time()*1000)}"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def format_sse_response(anth_msg: dict) -> bytes:
    events = []
    start_payload = {
        "type": "message_start",
        "message": {**anth_msg, "content": []},
    }
    events.append(f"event: message_start\ndata: {json.dumps(start_payload)}\n\n")

    for idx, block in enumerate(anth_msg["content"]):
        if block["type"] == "text":
            events.append(f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n")
            events.append(f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'text_delta', 'text': block['text']}})}\n\n")
            events.append(f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx})}\n\n")
        elif block["type"] == "tool_use":
            events.append(f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'tool_use', 'id': block['id'], 'name': block['name'], 'input': {}}})}\n\n")
            events.append(f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}})}\n\n")
            events.append(f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx})}\n\n")

    events.append(f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': anth_msg['stop_reason'], 'stop_sequence': None}, 'usage': {'output_tokens': anth_msg['usage']['output_tokens']}})}\n\n")
    events.append(f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n")
    return "".join(events).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        req = urllib.request.Request(f"{UPSTREAM_BASE}{self.path}", method="GET")
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
            self.end_headers()
            self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        if not self.path.startswith("/v1/messages"):
            req = urllib.request.Request(
                f"{UPSTREAM_BASE}{self.path}",
                data=raw_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1800) as resp:
                data = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            return

        body = json.loads(raw_body.decode("utf-8"))
        want_stream = bool(body.get("stream", False))
        oai_payload = json.dumps(anthropic_to_openai(body)).encode("utf-8")

        last_err = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    f"{UPSTREAM_BASE}/v1/chat/completions",
                    data=oai_payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    oai_resp = json.loads(resp.read().decode("utf-8"))
                anth_msg = openai_to_anthropic(oai_resp, body.get("model", DEFAULT_MODEL))
                if want_stream:
                    out = format_sse_response(anth_msg)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(out)
                else:
                    out = json.dumps(anth_msg).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(out)
                return
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))

        err_payload = json.dumps({
            "type": "error",
            "error": {"type": "api_error", "message": f"Proxy upstream error: {last_err}"},
        }).encode("utf-8")
        self.send_response(502)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(err_payload)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), Handler)
    server.serve_forever()
PY
chmod +x "$PROXY_SCRIPT"

  if [[ "$os_type" == "Linux" ]] && command -v systemctl >/dev/null 2>&1; then
    local unit_dir="$HOME/.config/systemd/user"
    mkdir -p "$unit_dir"
    cat <<UNIT > "${unit_dir}/inkling-proxy.service"
[Unit]
Description=Inkling Anthropic-to-OpenAI JSON-Repair Proxy (port ${PROXY_PORT})
After=network.target

[Service]
Type=simple
WorkingDirectory=${SETUP_DIR}
Environment=OLLAMA_UPSTREAM=${upstream_url}
Environment=DEFAULT_MODEL_ID=${active_model}
Environment=INKLING_PROXY_PORT=${PROXY_PORT}
ExecStart=${py_bin} ${PROXY_SCRIPT}
Restart=always
RestartSec=1
StandardOutput=append:/tmp/inkling-proxy.log
StandardError=append:/tmp/inkling-proxy.log

[Install]
WantedBy=default.target
UNIT

    systemctl --user daemon-reload
    systemctl --user enable inkling-proxy.service >/dev/null 2>&1 || true
    systemctl --user restart inkling-proxy.service
    loginctl enable-linger "$USER" 2>/dev/null || true
  else
    pkill -9 -f "[i]nkling-proxy.py" 2>/dev/null || true
    nohup env \
      OLLAMA_UPSTREAM="$upstream_url" \
      DEFAULT_MODEL_ID="$active_model" \
      INKLING_PROXY_PORT="$PROXY_PORT" \
      "$py_bin" "$PROXY_SCRIPT" >/tmp/inkling-proxy.log 2>&1 &
  fi

  until curl -sf "http://127.0.0.1:${PROXY_PORT}/health" >/dev/null 2>&1; do
    sleep 0.2
  done
}

parse_ctx() {
  case "${1,,}" in
    64|64k|65|65k|65536) echo "65536" ;;
    128|128k|131072) echo "131072" ;;
    256|256k|262144) echo "262144" ;;
    512|512k|524288) echo "524288" ;;
    1024|1024k|1m|1048576) echo "1048576" ;;
    *)
      if [[ "$1" =~ ^[0-9]+$ ]] && (( "$1" >= 8192 )); then
        echo "$1"
      else
        return 1
      fi
      ;;
  esac
}

if [[ $# -eq 0 ]]; then
  echo "No arguments provided -> defaulting to PROJECT_DIR=${WORKSPACE_DIR}, CONTEXT=256k (262144). Run '$(basename "$0") --help' for options."
fi

for arg in "$@"; do
  case "$arg" in
    -h|--help|help)
      print_usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option '${arg}'." >&2
      echo "" >&2
      print_usage >&2
      exit 1
      ;;
  esac

  if parsed_len="$(parse_ctx "$arg")"; then
    MAX_MODEL_LEN="$parsed_len"
    if (( MAX_MODEL_LEN >= 524288 )); then
      COMPACT_PCT="70"
    fi
  elif [[ "$arg" =~ ^[0-9]+$ ]] && (( "$arg" >= 10 && "$arg" <= 99 )); then
    COMPACT_PCT="$arg"
  elif [[ "$arg" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] && [[ ! -e "$arg" ]]; then
    MODEL_ID="$arg"
  elif [[ -d "$arg" ]] || [[ "$arg" == */* ]] || [[ "$arg" == "." ]] || [[ "$arg" == ".." ]]; then
    WORKSPACE_DIR="$(realpath -m "$arg" 2>/dev/null || python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$arg")"
  else
    echo "ERROR: Unrecognized parameter '${arg}'." >&2
    echo "Expected a context size (65k/128k/256k/512k/1m), compaction % (10-99), Hugging Face repo (org/model), or project path." >&2
    echo "" >&2
    print_usage >&2
    exit 1
  fi
done

if [[ -z "$MODEL_ID" ]]; then
  if [[ -t 0 ]]; then
    read -r -p "Hugging Face repo [${DEFAULT_MODEL_ID}]: " INPUT_REPO
    MODEL_ID="${INPUT_REPO:-$DEFAULT_MODEL_ID}"
  else
    MODEL_ID="$DEFAULT_MODEL_ID"
  fi
fi

# Run platform & hardware compatibility check before downloading/starting containers
check_hardware_compatibility "$MODEL_ID" "$MAX_MODEL_LEN"

ensure_ollama
ensure_docker

pkill -9 -x ollama 2>/dev/null || true
pkill -9 -f "[l]lama-server" 2>/dev/null || true
sleep 1

mkdir -p "$SETUP_DIR" "$HF_CACHE_DIR" "$WORKSPACE_DIR"

if [[ ! -f "${WORKSPACE_DIR}/CLAUDE.md" ]]; then
  cat <<'MD' > "${WORKSPACE_DIR}/CLAUDE.md"
# Tool Call & Context Rules
- Keep `Bash` tool calls concise (single commands or short pipelines). Use `Write` or `Edit` tools for creating or modifying multi-line files.
- Read targeted line ranges when inspecting large files.
MD
fi

VLLM_IMAGE="vllm/vllm-openai:inkling-2-mini"
if ! "${DOCKER_CMD[@]}" image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
  echo "Pulling ${VLLM_IMAGE}..."
  if ! "${DOCKER_CMD[@]}" pull "$VLLM_IMAGE"; then
    VLLM_IMAGE="vllm/vllm-openai:nightly"
    echo "Falling back to ${VLLM_IMAGE}..."
    "${DOCKER_CMD[@]}" pull "$VLLM_IMAGE"
  fi
fi

EXTRA_VLLM_ARGS=(--enable-auto-tool-choice)
if [[ "${MODEL_ID,,}" == *"inkling"* ]]; then
  EXTRA_VLLM_ARGS+=(
    --tool-call-parser inkling
    --reasoning-parser inkling
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
  )
else
  EXTRA_VLLM_ARGS+=(--tool-call-parser hermes)
fi

NEED_CREATE=1
if "${DOCKER_CMD[@]}" ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  ACTIVE_ARGS="$("${DOCKER_CMD[@]}" inspect -f '{{range .Args}}{{.}} {{end}}' "$CONTAINER_NAME")"
  ACTIVE_LEN="$(echo "$ACTIVE_ARGS" | grep -oE '\-\-max-model-len [0-9]+' | awk '{print $2}' || true)"
  ACTIVE_MODEL="$(echo "$ACTIVE_ARGS" | grep -oE '\-\-served-model-name [^ ]+' | awk '{print $2}' || true)"
  if [[ "$ACTIVE_LEN" == "$MAX_MODEL_LEN" && "$ACTIVE_MODEL" == "$MODEL_ID" ]] && curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "Reusing running ${CONTAINER_NAME} container (model=${MODEL_ID}, max-model-len=${MAX_MODEL_LEN})..."
    NEED_CREATE=0
  else
    echo "Recreating ${CONTAINER_NAME} (model=${MODEL_ID}, max-model-len=${MAX_MODEL_LEN})..."
    "${DOCKER_CMD[@]}" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
else
  "${DOCKER_CMD[@]}" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
fi

if (( NEED_CREATE == 1 )); then
  echo "Starting ${CONTAINER_NAME} (${MODEL_ID}, ctx=${MAX_MODEL_LEN}, FP8 KV)..."
  "${DOCKER_CMD[@]}" run -d \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -p "127.0.0.1:${VLLM_PORT}:8000" \
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
    -e HF_HOME=/root/.cache/huggingface \
    -e VLLM_USE_V1=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$VLLM_IMAGE" \
    "$MODEL_ID" \
    --served-model-name "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --max-model-len "$MAX_MODEL_LEN" \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.72 \
    --max-num-seqs 4 \
    --enable-prefix-caching \
    "${EXTRA_VLLM_ARGS[@]}" >/dev/null
fi

echo "Waiting for vLLM server on 127.0.0.1:${VLLM_PORT}..."
until curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; do
  if ! "${DOCKER_CMD[@]}" ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "ERROR: ${CONTAINER_NAME} exited unexpectedly. Last 40 log lines:"
    "${DOCKER_CMD[@]}" logs --tail 40 "$CONTAINER_NAME"
    exit 1
  fi
  sleep 2
done

ensure_proxy_service "http://127.0.0.1:${VLLM_PORT}" "$MODEL_ID"

echo "Launching Claude Code in ${WORKSPACE_DIR} (model=${MODEL_ID}, ctx=${MAX_MODEL_LEN}, autocompact=${COMPACT_PCT}%)..."
cd "$WORKSPACE_DIR"

export ANTHROPIC_BASE_URL="http://127.0.0.1:${PROXY_PORT}"
export ANTHROPIC_AUTH_TOKEN="vllm"
export ANTHROPIC_API_KEY=""
export ANTHROPIC_MODEL="$MODEL_ID"
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="$COMPACT_PCT"
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000
export API_TIMEOUT_MS=1800000

exec claude --model "$MODEL_ID" --dangerously-skip-permissions
EOF
chmod +x ~/start-vllm-inkling.sh
