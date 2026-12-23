"""Run an offline, frozen OpenAI CLIP ViT-B/32 image–text matching experiment."""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone


MODEL = "OpenAI CLIP ViT-B/32"
WEIGHTS_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
WEIGHTS_URL = f"https://openaipublic.azureedge.net/clip/models/{WEIGHTS_SHA256}/ViT-B-32.pt"
CLIP_COMMIT = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
CLIP_SOURCE = f"https://github.com/openai/CLIP/tree/{CLIP_COMMIT}"
CLIP_FILE_HASHES = {
    "clip/__init__.py": "d7930eb290ebed432116795c91473200d098451a94c0aedd4ae0f934f97955e8",
    "clip/clip.py": "9540f200fbf8145479fa655382a56dab048d238cc698b9cbd8df3b6d86d3f1b6",
    "clip/model.py": "9902cbe5ee90a1da2aa3e6f043e8a23dc1f8831193b963785c9af03d5c7bef2c",
    "clip/simple_tokenizer.py": "d1b09f10ed3d1e2c3439619cb98cbfacb92363dd8607526a43aa7fe2d60d15bad",
    "clip/bpe_simple_vocab_16e6.txt.gz": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
}
MIB = 1024**2
RUNTIME_MODULES = ("torch", "torchvision", "PIL", "ftfy", "packaging", "regex", "tqdm", "wcwidth", "colorama")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report readiness without loading weights or running inference.")
    parser.add_argument("--clip-source", type=Path, help="Local clone of the pinned OpenAI CLIP repository.")
    parser.add_argument("--deps", type=Path, help="Optional local folder for the small dependency wheels.")
    parser.add_argument("--weights", type=Path, help="Local OpenAI ViT-B-32.pt, verified against the official SHA-256.")
    parser.add_argument("--image", type=Path, help="One local bird image.")
    parser.add_argument("--candidate", action="append", metavar="LABEL[=PROMPT]",
                        help="Repeat for at least two species. A label alone uses 'a photo of a LABEL'.")
    parser.add_argument("--truth", help="Optional ground-truth label, exactly as supplied in --candidate.")
    parser.add_argument("--output", type=Path, help="New JSON file for a successful run.")
    args = parser.parse_args()
    if not args.check and not all((args.clip_source, args.weights, args.image, args.output)):
        parser.error("Inference requires --clip-source, --weights, --image, and --output.")
    if args.output and not args.check and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    return args


def dependencies(args):
    if args.deps:
        if not args.deps.is_dir():
            raise FileNotFoundError(f"Isolated dependency folder not found: {args.deps}")
        sys.path.append(str(args.deps.resolve()))
    return {name: (spec.origin if (spec := importlib.util.find_spec(name)) else None)
            for name in RUNTIME_MODULES}


def source_status(source):
    if not source:
        return {"root": None, "missing": ["--clip-source"], "mismatched": []}
    root = source.resolve()
    missing = []
    mismatched = []
    for name, expected in CLIP_FILE_HASHES.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        raw = path.read_bytes()
        if path.suffix == ".py":
            raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            mismatched.append(name)
    return {"root": str(root), "missing": missing, "mismatched": mismatched}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidates(values, truth):
    entries = []
    labels = set()
    for value in values or ():
        label, sep, text = value.partition("=")
        label = label.strip()
        prompt = text.strip() if sep else f"a photo of a {label}"
        if not label or not prompt or label in labels:
            raise ValueError("Provide distinct nonempty labels and nonempty prompts.")
        labels.add(label)
        entries.append({"label": label, "prompt": prompt})
    if len(entries) < 2:
        raise ValueError("Provide at least two --candidate options.")
    if truth is not None and truth not in labels:
        raise ValueError("--truth must exactly match one supplied candidate label.")
    return entries


def report_check(args, origins, source):
    torch = importlib.import_module("torch") if origins["torch"] else None
    cuda = bool(torch is not None and torch.cuda.is_available())
    driver_memory = torch.cuda.mem_get_info(0) if cuda else None
    weight_exists = bool(args.weights and args.weights.is_file())
    print(json.dumps({
        "status": "preflight_only",
        "python": sys.executable,
        "runtime_module_origins": origins,
        "clip_source": source,
        "weights": str(args.weights.resolve()) if args.weights else None,
        "weights_file_exists": weight_exists,
        "torch_version": torch.__version__ if torch else None,
        "torch_cuda_runtime": torch.version.cuda if torch else None,
        "cuda_available": cuda,
        "cuda_device": torch.cuda.get_device_name(0) if cuda else None,
        "device_free_bytes": driver_memory[0] if driver_memory else None,
        "device_total_bytes": driver_memory[1] if driver_memory else None,
    }, indent=2, ensure_ascii=False))


def run(args, origins, source):
    if not args.weights.is_file():
        raise FileNotFoundError(f"Local weights not found: {args.weights}. Inference requires the verified official archive.")
    if not args.image.is_file():
        raise FileNotFoundError(f"Local input image not found: {args.image}")
    if source["missing"]:
        raise FileNotFoundError(f"OpenAI CLIP source or bundled tokenizer missing: {', '.join(source['missing'])}")
    if source["mismatched"]:
        raise ValueError(f"OpenAI CLIP files differ from pinned commit {CLIP_COMMIT}: {', '.join(source['mismatched'])}")
    missing = [name for name, origin in origins.items() if origin is None]
    if missing:
        raise ModuleNotFoundError(f"Required modules missing: {', '.join(missing)}. See README for isolated options.")
    entries = candidates(args.candidate, args.truth)
    digest = sha256(args.weights)
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"ViT-B/32 checkpoint SHA-256 mismatch: {digest}. Refusing to deserialize this file.")

    import torch
    import torch.nn.functional as F
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA reported unavailable. Check the original GPU-enabled interpreter and device state.")

    sys.path.insert(0, source["root"])
    clip = importlib.import_module("clip")
    expected_init = Path(source["root"]) / "clip" / "__init__.py"
    if Path(clip.__file__).resolve() != expected_init.resolve():
        raise ImportError(f"Loaded a different clip module: {clip.__file__}")

    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    global_free_before, device_total = torch.cuda.mem_get_info(device)

    started = time.perf_counter()
    model, preprocess = clip.load(str(args.weights.resolve()), device=device, jit=False)
    model.eval()
    torch.cuda.synchronize(device)
    load_ms = (time.perf_counter() - started) * 1000
    load_peak = torch.cuda.max_memory_allocated(device)
    load_peak_reserved = torch.cuda.max_memory_reserved(device)
    after_load = torch.cuda.memory_allocated(device)

    prepare = time.perf_counter()
    with Image.open(args.image) as image:
        image_tensor = preprocess(image).unsqueeze(0)
    text_tokens = clip.tokenize([entry["prompt"] for entry in entries])
    prepare_ms = (time.perf_counter() - prepare) * 1000

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        image_embedding = F.normalize(model.encode_image(image_tensor.to(device)).float(), dim=-1)
        text_embeddings = F.normalize(model.encode_text(text_tokens.to(device)).float(), dim=-1)
        scores = (image_embedding @ text_embeddings.T).squeeze(0).cpu()
    torch.cuda.synchronize(device)
    inference_ms = (time.perf_counter() - started) * 1000
    inference_peak = torch.cuda.max_memory_allocated(device)
    inference_peak_reserved = torch.cuda.max_memory_reserved(device)
    global_free_after, _ = torch.cuda.mem_get_info(device)
    if not torch.isfinite(scores).all().item():
        raise RuntimeError("The model returned nonfinite similarity values.")

    similarities = scores.tolist()
    ordering = sorted(range(len(entries)), key=lambda index: (-similarities[index], index))
    for rank, index in enumerate(ordering, start=1):
        entries[index].update(rank=rank, cosine_similarity=similarities[index])
    prediction = entries[ordering[0]]["label"]
    output = {
        "status": "success",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "reference_clip_source": CLIP_SOURCE,
        "loaded_clip_module": str(expected_init),
        "weights_path": str(args.weights.resolve()),
        "weights_source": WEIGHTS_URL,
        "weights_sha256": digest,
        "image_path": str(args.image.resolve()),
        "image_sha256": sha256(args.image),
        "python": sys.executable,
        "torch_version": torch.__version__,
        "torchvision_version": importlib.metadata.version("torchvision"),
        "pillow_version": importlib.metadata.version("Pillow"),
        "torch_cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "candidate_order": entries,
        "ranked_labels": [entries[index]["label"] for index in ordering],
        "prediction": prediction,
        "known_label": args.truth,
        "sample_correct": prediction == args.truth if args.truth is not None else None,
        "load_ms": load_ms,
        "cpu_preprocess_and_tokenize_ms": prepare_ms,
        "inference_ms_one_cold_pass": inference_ms,
        "cuda_memory_mib": {
            "global_total": device_total / MIB,
            "global_free_before": global_free_before / MIB,
            "global_free_after": global_free_after / MIB,
            "process_allocated_after_load": after_load / MIB,
            "process_load_peak_allocated": load_peak / MIB,
            "process_load_peak_reserved": load_peak_reserved / MIB,
            "process_inference_peak_allocated": inference_peak / MIB,
            "process_inference_peak_reserved": inference_peak_reserved / MIB,
            "process_max_allocated": max(load_peak, inference_peak) / MIB,
            "process_max_reserved": max(load_peak_reserved, inference_peak_reserved) / MIB,
        },
    }
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(output, target, indent=2, ensure_ascii=False, allow_nan=False)
        target.write("\n")
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


def main():
    args = arguments()
    try:
        origins = dependencies(args)
        source = source_status(args.clip_source)
        if args.check:
            report_check(args, origins, source)
        else:
            run(args, origins, source)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if "out of memory" in str(exc).lower():
            print("CUDA 显存不足。保留运行日志并检查当前显存占用后再试。", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

