"""Start / talk to vLLM servers. One model per GPU.

  python -m l3d.vlm.serve --model reasoner --port 8100     # Qwen3.6-27B-FP8 (fp8 weight-only via Marlin on sm_86)
  python -m l3d.vlm.serve --model pointer  --port 8101     # Embodied-R1.5 (Qwen3-VL-8B based, bf16)
  python -m l3d.vlm.serve --model pointer_rynn --port 8101 # F2: RynnBrain-8B (Qwen3-VL-8B based, bf16); plan.py with
                                                           # L3D_POINTER=rynnbrain for its prompt format

Env: L3D_DATA (weights under $L3D_DATA/weights/<name>), vLLM from $L3D_DATA/envs/vlm.
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Optional

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")

MODELS: Dict[str, dict] = {
    "reasoner": dict(
        hf_id="Qwen/Qwen3.6-27B-FP8", path="Qwen3.6-27B-FP8", served="reasoner",
        # ~28 GB fp8 weights on a 48 GB A40: keep context short.
        args=["--max-model-len", "12288", "--gpu-memory-utilization", "0.92", "--max-num-seqs", "4",
              "--limit-mm-per-prompt", '{"image": 2, "video": 0}', "--reasoning-parser", "qwen3",
              "--enforce-eager"],
    ),
    "pointer": dict(
        hf_id="IffYuan/Embodied-R1.5", path="Embodied-R1.5", served="pointer",
        args=["--max-model-len", "12288", "--gpu-memory-utilization", "0.85", "--max-num-seqs", "8",
              "--limit-mm-per-prompt", '{"image": 2, "video": 0}'],
    ),
    # F2 second pointer model. Same base (Qwen3-VL-8B) and settings as Embodied-R1.5; served under the same name.
    "pointer_rynn": dict(
        hf_id="Alibaba-DAMO-Academy/RynnBrain-8B", path="RynnBrain-8B", served="pointer",
        args=["--max-model-len", "12288", "--gpu-memory-utilization", "0.85", "--max-num-seqs", "8",
              "--limit-mm-per-prompt", '{"image": 2, "video": 0}'],
    ),
}


def server_cmd(model: str, port: int) -> List[str]:
    m = MODELS[model]
    exe = os.path.join(os.environ.get("L3D_VLM_ENV", os.path.join(L3D_DATA, "envs/vlm")), "bin/vllm")
    args = list(m["args"])
    # L3D_VLLM_MAX_SEQS overrides --max-num-seqs (trinity, 48 GB Ada: the reasoner used ~7% of its KV cache at 4)
    if os.environ.get("L3D_VLLM_MAX_SEQS") and "--max-num-seqs" in args:
        args[args.index("--max-num-seqs") + 1] = os.environ["L3D_VLLM_MAX_SEQS"]
    return [exe, "serve", os.path.join(L3D_DATA, "weights", m["path"]), "--served-model-name", m["served"],
            "--port", str(port), "--host", "127.0.0.1", "--dtype", "bfloat16", *args]


def start(model: str, port: int, log_path: Optional[str] = None) -> subprocess.Popen:
    log = open(log_path or os.path.join(L3D_DATA, "logs/trackD", f"vllm_{model}_{port}.log"), "ab")
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    return subprocess.Popen(server_cmd(model, port), stdout=log, stderr=subprocess.STDOUT, env=env)


def wait_ready(base_url: str, timeout: float = 1500, proc: Optional[subprocess.Popen] = None) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {proc.returncode}")
        try:
            urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5).read()
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(base_url)


def encode_image(rgb) -> str:
    """numpy HxWx3 uint8 or PIL image -> PNG data URL."""
    from PIL import Image
    im = rgb if hasattr(rgb, "save") else Image.fromarray(rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Client:
    """Thin OpenAI-compatible client for one served model."""

    def __init__(self, base_url: str, model: str, enable_thinking: Optional[bool] = None):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=900)
        self.model = model
        self.enable_thinking = enable_thinking

    def chat(self, image, text: str, system: Optional[str] = None, max_tokens: int = 1024,
             temperature: float = 0.0, seed: int = 0) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": encode_image(image)}},
            {"type": "text", "text": text}]})
        extra = {}
        if self.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        r = self.c.chat.completions.create(model=self.model, messages=msgs, max_tokens=max_tokens,
                                           temperature=temperature, seed=seed, extra_body=extra)
        return r.choices[0].message.content or ""

    def chat_messages(self, messages: list, max_tokens: int = 1024, temperature: float = 0.0, seed: int = 0) -> str:
        """Multi-turn variant for the reactive agent (l3d/agent). `messages` are OpenAI-style; a content part
        {"type": "image", "image": <ndarray|PIL>} is converted to an image_url data URL. chat() is unchanged."""
        msgs = []
        for m in messages:
            c = m["content"]
            if isinstance(c, list):
                c = [{"type": "image_url", "image_url": {"url": encode_image(p["image"])}} if p.get("type") == "image" else p
                     for p in c]
            msgs.append({"role": m["role"], "content": c})
        extra = {}
        if self.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        r = self.c.chat.completions.create(model=self.model, messages=msgs, max_tokens=max_tokens,
                                           temperature=temperature, seed=seed, extra_body=extra)
        return r.choices[0].message.content or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--print-cmd", action="store_true")
    a = ap.parse_args()
    if a.print_cmd:
        print(" ".join(server_cmd(a.model, a.port)))
        return
    sys.exit(subprocess.call(server_cmd(a.model, a.port)))


if __name__ == "__main__":
    main()
