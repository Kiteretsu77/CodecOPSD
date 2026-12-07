#!/usr/bin/env python3
"""MiniMax-H3 Ref2VA with CodecOPSD from the command line, on a running ComfyUI.

Uploads the references to the ComfyUI server, builds the graph from the shipped template (api_workflows/, the same
graph as the example workflows), queues it, waits, and downloads the video. Python standard library only: any Python 3.9
or newer runs it, on the same machine as ComfyUI or not.

    I=assets/example_inputs
    python run.py --prompt "The girl of <Picture 1> does the karate moves of <Video 1> in the training hall of <Picture 2>." \\
        --reference $I/anime_karate_picture_1.jpg --reference $I/anime_karate_picture_2.jpg \\
        --reference $I/anime_karate_video_1.mp4 --out anime_karate.mp4

    python run.py --prompt $I/anime_karate_prompt.txt --reference $I/anime_karate_picture_1.jpg \\
        --reference $I/anime_karate_picture_2.jpg --reference $I/anime_karate_video_1.mp4 --width 832 --height 480 \\
        --frames 124 --seed 2026 --steps 6 --out anime_karate_long_prompt.mp4 --url http://127.0.0.1:8188

    python run.py --extra-acceleration --prompt $I/anime_karate_prompt.txt --reference $I/anime_karate_picture_1.jpg \\
        --reference $I/anime_karate_picture_2.jpg --reference $I/anime_karate_video_1.mp4 --out anime_karate_extra.mp4

    python run.py --extreme --prompt $I/anime_karate_prompt.txt --reference $I/anime_karate_picture_1.jpg \\
        --reference $I/anime_karate_picture_2.jpg --reference $I/anime_karate_video_1.mp4 --out anime_karate_extreme.mp4

References keep their order: pictures go to Load Image nodes, videos to Load Video nodes, each kind in the order given.
"""

import argparse
import hashlib
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATES = {6: "ref2va_flex6.json", 4: "ref2va_turbo4.json",  # --steps -> api_workflows/ template
             "extra_acceleration": "ref2va_extra_acceleration.json",  # --extra-acceleration
             "extreme": "ref2va_extreme.json"}  # --extreme
STEP_NAMES = {6: "Pika-H3-Flex, 6 steps", 4: "Pika-H3-Flex Turbo, 4 steps",
              "extra_acceleration": "Extra Acceleration: Pika-H3-Flex 6 steps, TAEH3 reference encode, SageAttention (when installed) + sparse attention, Sol-H3-VAE decode, fast video save",
              "extreme": "Extreme Acceleration: pi-H3 2 steps with its DWD decode head, TAEH3 reference encode, SageAttention (when installed) + sparse attention, fast video save"}
PIFLOW_NODES = ("Load LakonLab Adapter", "pi-Flow Scheduler", "DWD Decode")  # Extreme Acceleration: ComfyUI-piFlow
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif"}
MAX_PICTURES, MAX_VIDEOS = 9, 3  # the encode node's sockets
ENCODE = "CodecOPSDRef2VAEncode"
SAVES = ("SaveVideo", "FastSaveVideoCodecOPSD")  # ComfyUI's Save Video and our Save Video (fast)
REF_PREFIXES = ("ref_images.", "ref_videos.", "ref_video_audios.", "ref_audios.")
# (node type, input) -> ComfyUI model folder of the file it names
MODEL_INPUTS = {("UNETLoader", "unet_name"): "diffusion_models", ("CLIPLoader", "clip_name"): "text_encoders",
                ("VAELoader", "vae_name"): "vae", ("LoraLoaderModelOnly", "lora_name"): "loras",
                ("CodecOPSDLoRA", "lora_name"): "loras", ("Load LakonLab Adapter", "adapter_name"): "loras"}
APPROX_VAES = ("taeh3",)  # Load VAE lists these from models/vae_approx (ComfyUI nodes.py VAELoader.video_taes)
HF = "https://huggingface.co"
SOURCES = {
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors": f"{HF}/Comfy-Org/MiniMax-H3 (diffusion_models/)",
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": f"{HF}/Comfy-Org/MiniMax-H3 (text_encoders/)",
    "minimax_h3_video_vae_fp16.safetensors": f"{HF}/Comfy-Org/MiniMax-H3 (vae/)",
    "minimax_h3_sol_vae_fp16.safetensors": f"{HF}/Comfy-Org/MiniMax-H3 (vae/)",
    "taeh3.safetensors": "https://github.com/madebyollin/taehv (safetensors/)",
    "minimax_h3_audio_vae_fp32.safetensors": f"{HF}/Comfy-Org/MiniMax-H3 (vae/)",
    "pika_h3_flex_ref2va_comfy_bf16.safetensors": f"{HF}/Pika-Labs/Pika-H3-Flex (comfy/loras/)",
    "pika_h3_flex_turbo_4step_ref2va.safetensors": f"{HF}/Pika-Labs/Pika-H3-Flex-Turbo-LoRA",
    "codecopsd_minimax_h3_ref2va.safetensors": f"{HF}/HikariDawn/CodecOPSD-H3-Ref2VA",
    "pi_h3_2step_dwd_adapter_int8_convrot.safetensors": f"{HF}/Lakonik/pi-H3",
}


class RunError(Exception):
    pass


class Server:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def request(self, path, data=None, headers=None, timeout=60):
        req = urllib.request.Request(self.url + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RunError(f"ComfyUI is not reachable at {self.url} ({reason}). Start ComfyUI first "
                           "(python main.py in the ComfyUI folder), or pass its address with --url.") from None

    def json(self, path, body=None, timeout=60):
        data = None if body is None else json.dumps(body).encode()
        headers = {} if body is None else {"Content-Type": "application/json"}
        return json.loads(self.request(path, data, headers, timeout))

    def upload(self, path):
        """Upload a reference to ComfyUI's input folder under a name made from its content (an upload of the same file
        reuses it; another file of the same name never overwrites it). Returns the name to use in the graph."""
        data = path.read_bytes()
        name = f"codecopsd_{hashlib.sha256(data).hexdigest()[:12]}_{path.name}"
        boundary = uuid.uuid4().hex
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                 f"Content-Type: {ctype}\r\n\r\n".encode(), data, b"\r\n"]
        for key, value in (("type", "input"), ("overwrite", "true")):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
        parts.append(f"--{boundary}--\r\n".encode())
        try:
            r = json.loads(self.request("/upload/image", b"".join(parts),
                                        {"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=600))
        except urllib.error.HTTPError as e:
            raise RunError(f"upload of {path} failed: HTTP {e.code} {e.read()[:300]!r}") from None
        return f"{r['subfolder']}/{r['name']}" if r.get("subfolder") else r["name"]


def read_prompt(text):
    p = Path(text)
    try:
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    except OSError:  # a long prompt text is not a valid path
        pass
    return text


def check_args(args):
    if args.width % 32 or args.height % 32 or min(args.width, args.height) < 32:
        raise RunError(f"--width and --height must be multiples of 32, got {args.width} x {args.height}")
    if args.frames < 22 or (args.frames - 5) % 17:
        low = max(22, (args.frames - 5) // 17 * 17 + 5)
        raise RunError(f"--frames must be 17k + 5 at 24 fps (e.g. 124, 141, 158), got {args.frames}; nearest: "
                       f"{low} or {low + 17}")
    if args.steps not in TEMPLATES:
        raise RunError(f"--steps must be 6 ({STEP_NAMES[6]}) or 4 ({STEP_NAMES[4]}), got {args.steps}")
    pictures, videos = [], []
    for ref in args.reference:
        path = Path(ref).expanduser()
        if not path.is_file():
            raise RunError(f"reference not found: {ref}")
        suffix = path.suffix.lower()
        if suffix in PICTURES:
            pictures.append(path)
        elif suffix in VIDEOS:
            videos.append(path)
        else:
            raise RunError(f"reference {ref}: unknown type {suffix!r} (pictures: {sorted(PICTURES)}, videos: "
                           f"{sorted(VIDEOS)})")
    if len(pictures) > MAX_PICTURES or len(videos) > MAX_VIDEOS:
        raise RunError(f"at most {MAX_PICTURES} pictures and {MAX_VIDEOS} videos, got {len(pictures)} and {len(videos)}")
    return pictures, videos


def check_server(server, graph):
    """ComfyUI answers, the CodecOPSD nodes are loaded and every model file of the graph is in its folder."""
    stats = server.json("/system_stats")
    system = stats.get("system", {})
    gpus = ", ".join(d.get("name", "?") for d in stats.get("devices", []))
    print(f"[run] ComfyUI {system.get('comfyui_version', '?')} at {server.url} ({gpus})", flush=True)
    info = server.json(f"/object_info/{ENCODE}")
    if ENCODE not in info:
        raise RunError("the CodecOPSD nodes are not loaded in this ComfyUI: install the pack into "
                       "ComfyUI/custom_nodes/ComfyUI-CodecOPSD and look for [CodecOPSD] lines or IMPORT FAILED in "
                       "the ComfyUI log")
    for cls in sorted({v["class_type"] for v in graph.values()} & set(PIFLOW_NODES)):
        if cls not in server.json(f"/object_info/{urllib.parse.quote(cls)}"):
            raise RunError(f"Extreme Acceleration needs ComfyUI-piFlow ({cls!r} is not loaded): git clone "
                           "https://github.com/Lakonik/ComfyUI-piFlow into ComfyUI/custom_nodes and restart ComfyUI")
    missing, listed = [], {}
    for node in graph.values():
        for (cls, key), folder in MODEL_INPUTS.items():
            if node["class_type"] == cls and key in node["inputs"]:
                name = node["inputs"][key]
                if cls == "VAELoader" and name.startswith(APPROX_VAES):
                    folder = "vae_approx"
                if folder not in listed:
                    try:
                        listed[folder] = set(server.json(f"/models/{folder}"))
                    except urllib.error.HTTPError:
                        listed[folder] = None  # an old server without /models: the queue check reports it
                if listed[folder] is not None and name not in listed[folder]:
                    missing.append(f"  ComfyUI/models/{folder}/{name}    from {SOURCES.get(name, '?')}")
    if missing:
        raise RunError("model files missing on the ComfyUI server:\n" + "\n".join(missing))


def build_graph(template, prompt, pictures, videos, args):
    """The template with the run's prompt, size, length, seed and references (Load Image / Load Video nodes)."""
    graph = {k: v for k, v in template.items() if v["class_type"] not in ("LoadImage", "LoadVideo")}
    encode = next(v for v in graph.values() if v["class_type"] == ENCODE)
    inputs = {k: v for k, v in encode["inputs"].items() if not k.startswith(REF_PREFIXES)}
    inputs.update(prompt=prompt, width=args.width, height=args.height, length=args.frames)
    next_id = max(int(k) for k in graph if k.isdigit()) + 1
    for i, name in enumerate(pictures):
        graph[str(next_id)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        inputs[f"ref_images.ref_image_{i}"] = [str(next_id), 0]
        next_id += 1
    for i, name in enumerate(videos):
        graph[str(next_id)] = {"class_type": "LoadVideo", "inputs": {"file": name}}
        inputs[f"ref_videos.ref_video_{i}"] = [str(next_id), 0]
        next_id += 1
    encode["inputs"] = inputs
    for node in graph.values():
        if node["class_type"] == "RandomNoise":
            node["inputs"]["noise_seed"] = args.seed
        if node["class_type"] in SAVES:
            node["inputs"]["filename_prefix"] = "CodecOPSD/run"
    return graph


def queue(server, graph):
    try:
        return server.json("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})["prompt_id"]
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            err = json.loads(body)
        except ValueError:
            raise RunError(f"ComfyUI refused the graph: HTTP {e.code} {body[:500]!r}") from None
        lines = [f"ComfyUI refused the graph: {err.get('error', {}).get('message', '')}"]
        for node_id, ne in (err.get("node_errors") or {}).items():
            for x in ne.get("errors", []):
                lines.append(f"  {ne.get('class_type', node_id)}: {x.get('message')} {x.get('details', '')}".rstrip())
        raise RunError("\n".join(lines)) from None


def wait(server, prompt_id, timeout):
    t0 = time.time()
    last = t0
    while True:
        history = server.json(f"/history/{prompt_id}")
        if prompt_id in history:
            return history[prompt_id], time.time() - t0
        if time.time() - t0 > timeout:
            raise RunError(f"no result after {timeout:.0f} s (prompt {prompt_id} is still queued or running; see the "
                           "ComfyUI log)")
        if time.time() - last >= 30:
            last = time.time()
            print(f"[run] waiting, {last - t0:.0f} s", flush=True)
        time.sleep(1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", required=True, help="the prompt, or a text file holding it; <Picture 1>, <Video 1> ... "
                   "name the references in order")
    p.add_argument("--reference", action="append", default=[], metavar="FILE",
                   help="a reference picture or video (repeat, in order; up to 9 pictures and 3 videos)")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=124, help="frames at 24 fps, 17k + 5 (124 = 5.2 s)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, default=6, help=f"6: {STEP_NAMES[6]} (default); 4: {STEP_NAMES[4]}")
    p.add_argument("--extra-acceleration", action="store_true",
                   help="the Extra Acceleration workflow: Pika-H3-Flex 6 steps with TAEH3 reference encode, SageAttention (when "
                        "installed) + sparse attention, Sol-H3-VAE decode and fast video save; --steps is not used")
    p.add_argument("--extreme", action="store_true",
                   help="the Extreme Acceleration workflow: pi-H3 2 steps with its DWD decode head, otherwise as "
                        "--extra-acceleration; needs ComfyUI-piFlow; --steps is not used")
    p.add_argument("--out", default="result.mp4", help="where the video is written")
    p.add_argument("--url", default="http://127.0.0.1:8188", help="the ComfyUI server")
    p.add_argument("--timeout", type=float, default=3600, help="seconds to wait for the result")
    args = p.parse_args()
    try:
        pictures, videos = check_args(args)
        if args.extreme and args.extra_acceleration:
            raise RunError("--extreme and --extra-acceleration are two different workflows: give one of them")
        key = "extreme" if args.extreme else "extra_acceleration" if args.extra_acceleration else args.steps
        template = json.loads((HERE / "api_workflows" / TEMPLATES[key]).read_text())
        server = Server(args.url)
        check_server(server, template)
        prompt = read_prompt(args.prompt)
        names_p = [server.upload(x) for x in pictures]
        names_v = [server.upload(x) for x in videos]
        graph = build_graph(template, prompt, names_p, names_v, args)
        print(f"[run] {STEP_NAMES[key]}, {args.width} x {args.height}, {args.frames} frames, seed {args.seed}, "
              f"{len(pictures)} pictures + {len(videos)} videos", flush=True)
        prompt_id = queue(server, graph)
        entry, waited = wait(server, prompt_id, args.timeout)
        status = entry.get("status", {})
        if status.get("status_str") != "success":
            for kind, msg in status.get("messages", []):
                if kind == "execution_error":
                    raise RunError(f"the run failed in {msg.get('node_type')}: {msg.get('exception_message', '').strip()}")
            raise RunError(f"the run ended with status {status.get('status_str')!r}")
        stamps = {kind: msg.get("timestamp") for kind, msg in status.get("messages", [])}
        saves = [k for k, v in graph.items() if v["class_type"] in SAVES]  # not Load Video's input preview
        files = [f for k in saves for items in entry.get("outputs", {}).get(k, {}).values() if isinstance(items, list)
                 for f in items if isinstance(f, dict) and f.get("filename") and f.get("type", "output") == "output"]
        if not files:
            raise RunError("the run finished without a video output")
        f = files[0]
        query = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""),
                                        "type": f.get("type", "output")})
        data = server.request(f"/view?{query}", timeout=600)
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        run_s = (stamps.get("execution_success", 0) - stamps.get("execution_start", 0)) / 1000
        print(f"[run] done: {out} ({len(data) / 1e6:.1f} MB); ComfyUI run {run_s:.1f} s, waited {waited:.1f} s",
              flush=True)
    except RunError as e:
        print(f"[run] error: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
