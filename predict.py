from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, EncoderDecoderModel


os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_CPU_THREADS = os.cpu_count() or 1
DEFAULT_CPU_INTEROP_THREADS = max(1, min(4, DEFAULT_CPU_THREADS // 4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a fine-tuned Bert2Bert translation model.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("outputs") / "bert2bert-iwslt2015-en-vi" / "best_model",
    )
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-generation-length", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help=f"Number of PyTorch CPU compute threads. Default: all logical CPU threads ({DEFAULT_CPU_THREADS}).",
    )
    parser.add_argument(
        "--cpu-interop-threads",
        type=int,
        default=None,
        help=f"Number of PyTorch CPU inter-op threads. Default: {DEFAULT_CPU_INTEROP_THREADS}.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. `auto` prefers CUDA when available.",
    )
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    device_group.add_argument("--gpu", action="store_true", help="Force CUDA execution.")
    device_group.add_argument("--dml", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cuda-device-id", type=int, default=None, help="CUDA device index to use.")
    parser.add_argument("--dml-device-id", type=int, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def resolve_requested_device(args: argparse.Namespace) -> str:
    if args.dml or args.dml_device_id is not None:
        raise ValueError("DirectML is not supported. Use CUDA via `--gpu`/`--device cuda` or CPU via `--cpu`.")

    if args.cpu:
        if args.device == "cuda":
            raise ValueError("Cannot combine `--cpu` with `--device cuda`.")
        if args.cuda_device_id is not None:
            raise ValueError("`--cuda-device-id` cannot be used together with `--cpu`.")
        return "cpu"

    if args.gpu:
        if args.device == "cpu":
            raise ValueError("Cannot combine `--gpu` with `--device cpu`.")
        return "cuda"

    if args.cuda_device_id is not None:
        if args.device == "cpu":
            raise ValueError("`--cuda-device-id` requires CUDA or `--device auto`.")
        return "cuda"

    return args.device


def resolve_device(args: argparse.Namespace, requested_device: str | None = None):
    requested_device = requested_device or resolve_requested_device(args)
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but this PyTorch environment does not have CUDA. "
                "Install a CUDA-enabled PyTorch build and verify `torch.cuda.is_available()` returns True."
            )

        device_index = args.cuda_device_id if args.cuda_device_id is not None else 0
        device_count = torch.cuda.device_count()
        if device_index < 0 or device_index >= device_count:
            raise ValueError(f"`--cuda-device-id` must be between 0 and {max(device_count - 1, 0)}.")
        return torch.device(f"cuda:{device_index}")

    return torch.device("cpu")


def configure_runtime(args: argparse.Namespace, device) -> dict[str, object]:
    cpu_threads = args.cpu_threads or DEFAULT_CPU_THREADS
    cpu_interop_threads = (
        args.cpu_interop_threads if args.cpu_interop_threads is not None else DEFAULT_CPU_INTEROP_THREADS
    )

    if cpu_threads < 1:
        raise ValueError("--cpu-threads must be >= 1")
    if cpu_interop_threads < 1:
        raise ValueError("--cpu-interop-threads must be >= 1")

    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)

    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(cpu_interop_threads)

    mkldnn_backend = getattr(torch.backends, "mkldnn", None)
    if mkldnn_backend is not None:
        mkldnn_backend.enabled = True

    cuda_matmul_backend = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    cudnn_backend = getattr(torch.backends, "cudnn", None)
    if device.type == "cuda":
        if cuda_matmul_backend is not None:
            cuda_matmul_backend.allow_tf32 = True
        if cudnn_backend is not None:
            cudnn_backend.benchmark = True

    return {
        "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": bool(getattr(mkldnn_backend, "enabled", False)),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_tf32_enabled": bool(getattr(cuda_matmul_backend, "allow_tf32", False)),
        "cudnn_benchmark": bool(getattr(cudnn_backend, "benchmark", False)),
    }


def normalize_text(value: str) -> str:
    return " ".join(str(value).strip().split())


def use_early_stopping(num_beams: int) -> bool:
    return num_beams > 1


def main() -> None:
    args = parse_args()
    if args.text is None:
        raise ValueError("Please provide --text for inference.")

    requested_device = resolve_requested_device(args)
    device = resolve_device(args, requested_device)
    runtime_config = configure_runtime(args, device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = EncoderDecoderModel.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    encoded = tokenizer(
        args.text,
        truncation=True,
        max_length=args.max_source_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device, non_blocking=device.type == "cuda") for key, value in encoded.items()}

    with torch.inference_mode():
        generated_tokens = model.generate(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            max_length=args.max_generation_length,
            num_beams=args.num_beams,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            early_stopping=use_early_stopping(args.num_beams),
            use_cache=False,
        )

    translation = normalize_text(tokenizer.decode(generated_tokens[0], skip_special_tokens=True))
    payload = {
        "translation": translation,
        "requested_device": requested_device,
        "device": str(device),
        "cpu_threads": runtime_config["cpu_threads"],
        "cpu_interop_threads": runtime_config["cpu_interop_threads"],
        "mkldnn_enabled": runtime_config["mkldnn_enabled"],
        "cuda_available": runtime_config["cuda_available"],
        "cuda_device_count": runtime_config["cuda_device_count"],
        "cuda_device_name": runtime_config["cuda_device_name"],
        "cuda_tf32_enabled": runtime_config["cuda_tf32_enabled"],
        "cudnn_benchmark": runtime_config["cudnn_benchmark"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
