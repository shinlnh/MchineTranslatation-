from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import sacrebleu
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, EncoderDecoderModel, get_linear_schedule_with_warmup


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_DATA_DIR = Path(r"F:\AIDataset\NLP\IWSLT2015")
DEFAULT_ENCODER_MODEL_NAME = "google-bert/bert-base-multilingual-cased"
DEFAULT_DECODER_MODEL_NAME = "google-bert/bert-base-multilingual-cased"
TOTAL_LOGICAL_CPU_THREADS = os.cpu_count() or 1
FULL_SPEED_CPU_THREADS = TOTAL_LOGICAL_CPU_THREADS
FULL_SPEED_CPU_INTEROP_THREADS = max(1, min(4, TOTAL_LOGICAL_CPU_THREADS // 4))
FULL_SPEED_NUM_WORKERS = 0 if TOTAL_LOGICAL_CPU_THREADS <= 4 else min(8, max(1, TOTAL_LOGICAL_CPU_THREADS // 4))
BACKGROUND_CPU_THREADS = max(1, min(4, TOTAL_LOGICAL_CPU_THREADS // 6))
BACKGROUND_CPU_INTEROP_THREADS = 1
BACKGROUND_NUM_WORKERS = 0
TRAIN_FILE = "iwslt2015-en-vi_train.csv"
VALID_FILE = "iwslt2015-en-vi_valid.csv"
TEST_FILE = "iwslt2015-en-vi_test.csv"
TRAINER_STATE_FILE = "trainer_state.pt"
LAST_CHECKPOINT_POINTER_FILE = "last_checkpoint_path.txt"
LAST_BEST_CHECKPOINT_POINTER_FILE = "last_best_checkpoint_path.txt"
SOURCE_COLUMN_ALIASES = ("source_text", "source", "src_text", "en", "input_text")
TARGET_COLUMN_ALIASES = ("target_text", "target", "tgt_text", "vi", "label_text")


class TranslationDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer,
        max_source_length: int,
        max_target_length: int,
    ) -> None:
        self.source_texts = dataframe["source_text"].tolist()
        self.target_texts = dataframe["target_text"].tolist()
        self.input_encodings = tokenizer(
            self.source_texts,
            truncation=True,
            max_length=max_source_length,
        )
        self.label_encodings = tokenizer(
            self.target_texts,
            truncation=True,
            max_length=max_target_length,
        )

    def __len__(self) -> int:
        return len(self.source_texts)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_encodings["input_ids"][index],
            "attention_mask": self.input_encodings["attention_mask"][index],
            "labels": self.label_encodings["input_ids"][index],
            "reference_text": self.target_texts[index],
        }


class TranslationCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        input_ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
        attention_masks = [torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch]
        labels = [torch.tensor(item["labels"], dtype=torch.long) for item in batch]

        padded_labels = pad_sequence(labels, batch_first=True, padding_value=self.pad_token_id)
        padded_labels[padded_labels == self.pad_token_id] = -100

        return {
            "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id),
            "attention_mask": pad_sequence(attention_masks, batch_first=True, padding_value=0),
            "labels": padded_labels,
            "reference_texts": [item["reference_text"] for item in batch],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a BERT encoder + BERT decoder model for English-to-Vietnamese translation."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--encoder-model-name", type=str, default=DEFAULT_ENCODER_MODEL_NAME)
    parser.add_argument("--decoder-model-name", type=str, default=DEFAULT_DECODER_MODEL_NAME)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Load model/tokenizer weights from a saved checkpoint directory before continuing training.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "bert2bert-iwslt2015-en-vi",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=0,
        help="Accepted for compatibility but ignored. Training-time evaluation is disabled.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="Accepted for compatibility but ignored. Training now saves only `last_checkpoint` at epoch end.",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--max-generation-length", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes. Default: auto by runtime profile.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help=(
            "Number of PyTorch CPU compute threads. "
            "Default: auto by runtime profile (full speed when idle, reduced when another Python GPU job is active)."
        ),
    )
    parser.add_argument(
        "--cpu-interop-threads",
        type=int,
        default=None,
        help="Number of PyTorch CPU inter-op threads. Default: auto by runtime profile.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. `auto` prefers CUDA when available.",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        choices=("auto", "off", "fp16", "bf16"),
        default="auto",
        help="Mixed precision mode for CUDA. `auto` prefers bf16 when supported, else fp16.",
    )
    parser.add_argument(
        "--tensorboard",
        dest="tensorboard",
        action="store_true",
        default=True,
        help="Enable TensorBoard logging.",
    )
    parser.add_argument(
        "--no-tensorboard",
        dest="tensorboard",
        action="store_false",
        help="Disable TensorBoard logging.",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="Override the TensorBoard log directory. Default: <output-dir>/tensorboard/<timestamp>.",
    )
    parser.add_argument(
        "--tensorboard-step-interval",
        type=int,
        default=50,
        help="Write step-level training loss and learning rate every N optimizer steps.",
    )
    parser.add_argument("--seed", type=int, default=42)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    device_group.add_argument("--gpu", action="store_true", help="Force CUDA execution.")
    device_group.add_argument("--dml", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cuda-device-id", type=int, default=None, help="CUDA device index to use.")
    parser.add_argument("--dml-device-id", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument(
        "--run-final-test",
        action="store_true",
        help="Run test-set generation after training. Disabled by default because evaluation is slow.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_text(value: object) -> str:
    return " ".join(str(value).strip().split())


def find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if alias in columns:
            return alias
    return None


def read_split(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {csv_path}")

    dataframe = pd.read_csv(csv_path)
    source_column = find_column(dataframe.columns.tolist(), SOURCE_COLUMN_ALIASES)
    target_column = find_column(dataframe.columns.tolist(), TARGET_COLUMN_ALIASES)
    if source_column is None or target_column is None:
        raise ValueError(
            f"{csv_path} must contain one source column from {SOURCE_COLUMN_ALIASES} "
            f"and one target column from {TARGET_COLUMN_ALIASES}. "
            f"Available columns: {dataframe.columns.tolist()}"
        )

    dataframe = dataframe[[source_column, target_column]].dropna().copy()
    dataframe.columns = ["source_text", "target_text"]
    dataframe["source_text"] = dataframe["source_text"].map(normalize_text)
    dataframe["target_text"] = dataframe["target_text"].map(normalize_text)
    dataframe = dataframe[
        (dataframe["source_text"] != "") & (dataframe["target_text"] != "")
    ].reset_index(drop=True)
    return dataframe


def maybe_limit(dataframe: pd.DataFrame | None, limit: int | None) -> pd.DataFrame | None:
    if dataframe is None:
        return None
    if limit is None or limit <= 0:
        return dataframe.reset_index(drop=True)
    return dataframe.iloc[:limit].reset_index(drop=True)


def move_batch_to_device(batch: dict[str, Any], device) -> dict[str, Any]:
    non_blocking = device.type == "cuda"
    return {
        key: value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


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


def detect_active_gpu_python_processes() -> list[int]:
    nvidia_smi_path = shutil.which("nvidia-smi")
    if nvidia_smi_path is None:
        return []

    try:
        completed = subprocess.run(
            [
                nvidia_smi_path,
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if completed.returncode != 0 or not completed.stdout.strip():
        return []

    current_pid = os.getpid()
    active_pids: list[int] = []
    reader = csv.reader(line for line in completed.stdout.splitlines() if line.strip())
    for row in reader:
        if len(row) < 2:
            continue

        pid_text = row[0].strip()
        process_name = Path(row[1].strip()).name.lower()
        try:
            pid = int(pid_text)
        except ValueError:
            continue

        if pid == current_pid or "python" not in process_name:
            continue

        active_pids.append(pid)

    return sorted(set(active_pids))


def choose_auto_runtime_profile(device) -> dict[str, object]:
    active_gpu_python_pids = detect_active_gpu_python_processes()
    if device.type == "cuda":
        return {
            "cpu_threads": FULL_SPEED_CPU_THREADS,
            "cpu_interop_threads": FULL_SPEED_CPU_INTEROP_THREADS,
            "num_workers": FULL_SPEED_NUM_WORKERS,
            "runtime_profile": "cuda",
            "active_gpu_python_pids": active_gpu_python_pids,
            "pin_memory": True,
        }

    if active_gpu_python_pids:
        return {
            "cpu_threads": BACKGROUND_CPU_THREADS,
            "cpu_interop_threads": BACKGROUND_CPU_INTEROP_THREADS,
            "num_workers": BACKGROUND_NUM_WORKERS,
            "runtime_profile": "background_cpu",
            "active_gpu_python_pids": active_gpu_python_pids,
            "pin_memory": False,
        }

    return {
        "cpu_threads": FULL_SPEED_CPU_THREADS,
        "cpu_interop_threads": FULL_SPEED_CPU_INTEROP_THREADS,
        "num_workers": FULL_SPEED_NUM_WORKERS,
        "runtime_profile": "full_speed_cpu",
        "active_gpu_python_pids": [],
        "pin_memory": False,
    }


def configure_runtime(args: argparse.Namespace, device) -> dict[str, object]:
    auto_profile = choose_auto_runtime_profile(device)
    cpu_threads = args.cpu_threads or int(auto_profile["cpu_threads"])
    cpu_interop_threads = (
        args.cpu_interop_threads if args.cpu_interop_threads is not None else int(auto_profile["cpu_interop_threads"])
    )
    num_workers = args.num_workers if args.num_workers is not None else int(auto_profile["num_workers"])

    if cpu_threads < 1:
        raise ValueError("--cpu-threads must be >= 1")
    if cpu_interop_threads < 1:
        raise ValueError("--cpu-interop-threads must be >= 1")
    if num_workers < 0:
        raise ValueError("--num-workers must be >= 0")

    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(cpu_interop_threads)

    mkldnn_backend = getattr(torch.backends, "mkldnn", None)
    if mkldnn_backend is not None:
        mkldnn_backend.enabled = True

    cuda_matmul_backend = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    cudnn_backend = getattr(torch.backends, "cudnn", None)
    if device.type == "cuda":
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if cuda_matmul_backend is not None:
            cuda_matmul_backend.allow_tf32 = True
        if cudnn_backend is not None:
            cudnn_backend.benchmark = True

    cuda_device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    cuda_device_capability = list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None

    return {
        "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": bool(getattr(mkldnn_backend, "enabled", False)),
        "tokenizer_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
        "num_workers": num_workers,
        "runtime_profile": str(auto_profile["runtime_profile"]),
        "active_gpu_python_pids": list(auto_profile["active_gpu_python_pids"]),
        "pin_memory": bool(auto_profile["pin_memory"]),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_name": cuda_device_name,
        "cuda_device_capability": cuda_device_capability,
        "cuda_tf32_enabled": bool(getattr(cuda_matmul_backend, "allow_tf32", False)),
        "cudnn_benchmark": bool(getattr(cudnn_backend, "benchmark", False)),
        "float32_matmul_precision": torch.get_float32_matmul_precision()
        if hasattr(torch, "get_float32_matmul_precision")
        else None,
    }


def dataloader_worker_init_fn(_: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)


def build_dataloader(
    dataframe: pd.DataFrame,
    tokenizer,
    batch_size: int,
    max_source_length: int,
    max_target_length: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = TranslationDataset(dataframe, tokenizer, max_source_length, max_target_length)
    collator = TranslationCollator(tokenizer.pad_token_id)

    dataloader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "collate_fn": collator,
    }
    if num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = 2
        dataloader_kwargs["worker_init_fn"] = dataloader_worker_init_fn

    return DataLoader(dataset, **dataloader_kwargs)


def use_early_stopping(num_beams: int) -> bool:
    return num_beams > 1


def cuda_supports_bf16() -> bool:
    is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
    if not callable(is_bf16_supported):
        return False
    try:
        return bool(is_bf16_supported())
    except TypeError:
        return bool(is_bf16_supported(torch.cuda.current_device()))


def resolve_mixed_precision(device, mixed_precision_mode: str) -> dict[str, object]:
    if device.type != "cuda" or mixed_precision_mode == "off":
        return {"mode": "off", "dtype": None, "enabled": False}

    if mixed_precision_mode == "auto":
        mode = "bf16" if cuda_supports_bf16() else "fp16"
    else:
        mode = mixed_precision_mode

    if mode == "bf16" and not cuda_supports_bf16():
        raise ValueError("`--mixed-precision bf16` was requested, but this CUDA device/PyTorch build does not support bf16.")

    amp_dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    return {"mode": mode, "dtype": amp_dtype, "enabled": True}


def get_autocast_context(device, amp_dtype):
    if device.type != "cuda" or amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def create_grad_scaler(device, amp_mode: str):
    if device.type != "cuda" or amp_mode != "fp16":
        return None
    amp_namespace = getattr(torch, "amp", None)
    if amp_namespace is not None and hasattr(amp_namespace, "GradScaler"):
        try:
            return amp_namespace.GradScaler("cuda", enabled=True)
        except TypeError:
            return amp_namespace.GradScaler(enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def resolve_checkpoint_path(checkpoint_path: Path | None) -> Path | None:
    if checkpoint_path is None:
        return None
    if checkpoint_path.is_file():
        try:
            resolved_path = Path(checkpoint_path.read_text(encoding="utf-8").strip())
        except OSError:
            return checkpoint_path
        return resolved_path
    return checkpoint_path


def load_model_and_tokenizer(args: argparse.Namespace):
    if args.resume_from_checkpoint is not None:
        checkpoint_dir = resolve_checkpoint_path(args.resume_from_checkpoint)
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        model = EncoderDecoderModel.from_pretrained(checkpoint_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.encoder_model_name)
        model = EncoderDecoderModel.from_encoder_decoder_pretrained(
            args.encoder_model_name,
            args.decoder_model_name,
        )

    if tokenizer.pad_token_id is None or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError(
            "The selected tokenizer must define pad_token_id, cls_token_id, and sep_token_id for Bert2Bert training."
        )

    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.eos_token_id = tokenizer.sep_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.use_cache = False
    model.config.tie_word_embeddings = False

    if hasattr(model, "generation_config"):
        model.generation_config.decoder_start_token_id = tokenizer.cls_token_id
        model.generation_config.eos_token_id = tokenizer.sep_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.max_length = args.max_generation_length
        model.generation_config.num_beams = args.num_beams
        model.generation_config.no_repeat_ngram_size = args.no_repeat_ngram_size
        model.generation_config.early_stopping = use_early_stopping(args.num_beams)
        model.generation_config.use_cache = False

    return model, tokenizer


def summarize_generation_metrics(predictions: list[str], references: list[str]) -> dict[str, object]:
    bleu = sacrebleu.corpus_bleu(predictions, [references]).score if predictions else 0.0
    exact_match = (
        float(sum(prediction == reference for prediction, reference in zip(predictions, references))) / len(predictions)
        if predictions
        else 0.0
    )
    return {
        "bleu": float(bleu),
        "exact_match": exact_match,
        "samples": [
            {
                "prediction": predictions[index],
                "reference": references[index],
            }
            for index in range(min(5, len(predictions)))
        ],
    }


def train_one_epoch(
    model,
    dataloader: DataLoader,
    optimizer: AdamW,
    scheduler,
    device,
    epoch_index: int,
    total_epochs: int,
    gradient_accumulation_steps: int,
    amp_dtype,
    grad_scaler,
    tensorboard_writer,
    tensorboard_step_interval: int,
    global_step: int,
    step_callback: Callable[[int, float], None] | None = None,
) -> tuple[float, int]:
    model.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch_index}/{total_epochs} [train]", leave=False)
    for step, batch in enumerate(progress_bar, start=1):
        batch = move_batch_to_device(batch, device)
        batch.pop("reference_texts", None)

        with get_autocast_context(device, amp_dtype):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
        running_loss += float(loss.item())

        scaled_loss = loss / gradient_accumulation_steps
        if grad_scaler is not None:
            grad_scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = step % gradient_accumulation_steps == 0 or step == len(dataloader)
        if should_step:
            if grad_scaler is not None:
                grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if grad_scaler is not None:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if (
                tensorboard_writer is not None
                and tensorboard_step_interval > 0
                and (global_step == 1 or global_step % tensorboard_step_interval == 0)
            ):
                tensorboard_writer.add_scalar("train/loss_step", float(loss.item()), global_step)
                tensorboard_writer.add_scalar("train/learning_rate_step", float(scheduler.get_last_lr()[0]), global_step)
            if step_callback is not None:
                step_callback(global_step, float(loss.item()))
                model.train()

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(len(dataloader), 1), global_step


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    dataloader: DataLoader,
    device,
    split_name: str,
    max_generation_length: int,
    num_beams: int,
    no_repeat_ngram_size: int,
    amp_dtype,
) -> tuple[float, dict[str, object]]:
    model.eval()
    running_loss = 0.0
    predictions: list[str] = []
    references: list[str] = []

    progress_bar = tqdm(dataloader, desc=f"{split_name} eval", leave=False)
    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)
        reference_texts = [normalize_text(text) for text in batch.pop("reference_texts")]

        with get_autocast_context(device, amp_dtype):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            running_loss += float(outputs.loss.item())

            generated_tokens = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_length=max_generation_length,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                early_stopping=use_early_stopping(num_beams),
                use_cache=False,
            )
        generated_texts = [
            normalize_text(text)
            for text in tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        ]
        predictions.extend(generated_texts)
        references.extend(reference_texts)

    metrics = summarize_generation_metrics(predictions, references)
    metrics["loss"] = running_loss / max(len(dataloader), 1)
    return metrics["loss"], metrics


def save_json(payload: dict[str, object], output_path: Path) -> None:
    def to_serializable(value):
        if isinstance(value, dict):
            return {str(key): to_serializable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [to_serializable(item) for item in value]
        if isinstance(value, tuple):
            return [to_serializable(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        return value

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(to_serializable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def save_model_checkpoint(model, tokenizer, output_dir: Path) -> None:
    temp_output_dir = output_dir.with_name(f"{output_dir.name}.tmp")
    backup_output_dir = output_dir.with_name(f"{output_dir.name}.prev")

    shutil.rmtree(temp_output_dir, ignore_errors=True)
    temp_output_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    model.save_pretrained(
        temp_output_dir,
        state_dict=state_dict,
        safe_serialization=True,
        max_shard_size="10GB",
    )
    tokenizer.save_pretrained(temp_output_dir)

    shutil.rmtree(backup_output_dir, ignore_errors=True)
    if output_dir.exists():
        output_dir.replace(backup_output_dir)
    temp_output_dir.replace(output_dir)
    shutil.rmtree(backup_output_dir, ignore_errors=True)


def save_training_state(
    output_dir: Path,
    optimizer: AdamW,
    scheduler,
    grad_scaler,
    resume_epoch: int,
    global_step: int,
    best_valid_bleu: float,
) -> None:
    torch.save(
        {
            "resume_epoch": int(resume_epoch),
            "global_step": int(global_step),
            "best_valid_bleu": float(best_valid_bleu),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "grad_scaler_state": grad_scaler.state_dict() if grad_scaler is not None else None,
        },
        output_dir / TRAINER_STATE_FILE,
    )


def load_training_state(checkpoint_dir: Path | None) -> dict[str, Any] | None:
    checkpoint_dir = resolve_checkpoint_path(checkpoint_dir)
    if checkpoint_dir is None:
        return None

    trainer_state_path = checkpoint_dir / TRAINER_STATE_FILE
    if not trainer_state_path.exists():
        return None

    return torch.load(trainer_state_path, map_location="cpu")


def save_training_checkpoint(
    model,
    tokenizer,
    optimizer: AdamW,
    scheduler,
    grad_scaler,
    output_dir: Path,
    resume_epoch: int,
    global_step: int,
    best_valid_bleu: float,
) -> None:
    save_model_checkpoint(model, tokenizer, output_dir)
    save_training_state(
        output_dir=output_dir,
        optimizer=optimizer,
        scheduler=scheduler,
        grad_scaler=grad_scaler,
        resume_epoch=resume_epoch,
        global_step=global_step,
        best_valid_bleu=best_valid_bleu,
    )


def format_step_checkpoint_dir(checkpoints_root: Path, resume_epoch: int, global_step: int) -> Path:
    return checkpoints_root / f"epoch-{resume_epoch:03d}-step-{global_step:07d}"


def format_best_checkpoint_dir(checkpoints_root: Path, resume_epoch: int, global_step: int, bleu: float) -> Path:
    checkpoint_name = f"epoch-{resume_epoch:03d}-step-{global_step:07d}-bleu-{bleu:.4f}".replace(".", "_")
    return checkpoints_root / checkpoint_name


def write_checkpoint_pointer(pointer_path: Path, checkpoint_dir: Path) -> None:
    pointer_path.write_text(str(checkpoint_dir), encoding="utf-8")


def read_checkpoint_pointer(pointer_path: Path) -> Path | None:
    if not pointer_path.exists():
        return None

    try:
        checkpoint_path = Path(pointer_path.read_text(encoding="utf-8").strip())
    except OSError:
        return None

    return checkpoint_path if checkpoint_path.exists() else None


def format_tensorboard_samples(samples: list[dict[str, str]], title: str) -> str:
    lines = [f"# {title}"]
    for index, sample in enumerate(samples[:3], start=1):
        lines.append(f"## Sample {index}")
        lines.append(f"- Prediction: {sample['prediction']}")
        lines.append(f"- Reference: {sample['reference']}")
    return "\n".join(lines)


def create_tensorboard_writer(
    enabled: bool,
    output_dir: Path,
    tensorboard_dir: Path | None,
) -> tuple[Any | None, Path | None]:
    if not enabled:
        return None, None

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError(
            "TensorBoard logging is enabled, but the `tensorboard` package is not installed. "
            "Install it with `venv\\Scripts\\python.exe -m pip install tensorboard`."
        ) from exc

    log_dir = tensorboard_dir or (output_dir / "tensorboard" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir)), log_dir


def log_epoch_to_tensorboard(
    writer,
    epoch: int,
    train_loss: float,
    valid_metrics: dict[str, object],
    learning_rate: float,
) -> None:
    if writer is None:
        return

    writer.add_scalar("epoch/train_loss", train_loss, epoch)
    writer.add_scalar("epoch/valid_loss", float(valid_metrics["loss"]), epoch)
    writer.add_scalar("epoch/valid_bleu", float(valid_metrics["bleu"]), epoch)
    writer.add_scalar("epoch/valid_exact_match", float(valid_metrics["exact_match"]), epoch)
    writer.add_scalar("epoch/learning_rate", learning_rate, epoch)


def log_validation_step_to_tensorboard(
    writer,
    global_step: int,
    valid_metrics: dict[str, object],
    learning_rate: float,
) -> None:
    if writer is None:
        return

    writer.add_scalar("step/valid_loss", float(valid_metrics["loss"]), global_step)
    writer.add_scalar("step/valid_bleu", float(valid_metrics["bleu"]), global_step)
    writer.add_scalar("step/valid_exact_match", float(valid_metrics["exact_match"]), global_step)
    writer.add_scalar("step/learning_rate", learning_rate, global_step)


def log_test_to_tensorboard(writer, test_metrics: dict[str, object]) -> None:
    if writer is None:
        return

    writer.add_scalar("test/loss", float(test_metrics["loss"]), 0)
    writer.add_scalar("test/bleu", float(test_metrics["bleu"]), 0)
    writer.add_scalar("test/exact_match", float(test_metrics["exact_match"]), 0)
    writer.add_text("test/samples", format_tensorboard_samples(test_metrics["samples"], "Test Samples"), 0)


def main() -> None:
    args = parse_args()
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be >= 1")
    if args.eval_steps < 0:
        raise ValueError("--eval-steps must be >= 0")
    if args.save_steps < 0:
        raise ValueError("--save-steps must be >= 0")

    set_seed(args.seed)

    requested_device = resolve_requested_device(args)
    device = resolve_device(args, requested_device)
    runtime_config = configure_runtime(args, device)
    mixed_precision_config = resolve_mixed_precision(device, args.mixed_precision)
    grad_scaler = create_grad_scaler(device, str(mixed_precision_config["mode"]))
    effective_num_workers = int(runtime_config["num_workers"])
    pin_memory = bool(runtime_config["pin_memory"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_writer, tensorboard_log_dir = create_tensorboard_writer(
        enabled=args.tensorboard,
        output_dir=args.output_dir,
        tensorboard_dir=args.tensorboard_dir,
    )

    train_full = read_split(args.data_dir / TRAIN_FILE)
    valid_full = read_split(args.data_dir / VALID_FILE)
    test_path = args.data_dir / TEST_FILE
    test_full = read_split(test_path) if test_path.exists() else None

    train_df = maybe_limit(train_full, args.max_train_samples)
    valid_df = maybe_limit(valid_full, args.max_valid_samples)
    test_df = maybe_limit(test_full, args.max_test_samples)
    resolved_resume_checkpoint = resolve_checkpoint_path(args.resume_from_checkpoint)

    model, tokenizer = load_model_and_tokenizer(args)
    model.to(device)

    train_loader = build_dataloader(
        train_df,
        tokenizer,
        batch_size=args.train_batch_size,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        shuffle=True,
        num_workers=effective_num_workers,
        pin_memory=pin_memory,
    )
    test_loader = (
        build_dataloader(
            test_df,
            tokenizer,
            batch_size=args.eval_batch_size,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            shuffle=False,
            num_workers=effective_num_workers,
            pin_memory=pin_memory,
        )
        if test_df is not None and args.run_final_test
        else None
    )

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = max(math.ceil(len(train_loader) / args.gradient_accumulation_steps), 1)
    total_steps = max(steps_per_epoch * args.epochs, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    resumed_training_state = load_training_state(args.resume_from_checkpoint)
    start_epoch = 1
    best_valid_bleu = -1.0
    global_step = 0
    if resumed_training_state is not None:
        optimizer.load_state_dict(resumed_training_state["optimizer_state"])
        scheduler.load_state_dict(resumed_training_state["scheduler_state"])
        if grad_scaler is not None and resumed_training_state.get("grad_scaler_state") is not None:
            grad_scaler.load_state_dict(resumed_training_state["grad_scaler_state"])
        start_epoch = max(1, int(resumed_training_state.get("resume_epoch", 1)))
        best_valid_bleu = float(resumed_training_state.get("best_valid_bleu", -1.0))
        global_step = int(resumed_training_state.get("global_step", 0))
    best_valid_metrics_path = args.output_dir / "best_valid_metrics.json"
    if best_valid_bleu < 0.0 and best_valid_metrics_path.exists():
        try:
            best_valid_payload = json.loads(best_valid_metrics_path.read_text(encoding="utf-8"))
            best_valid_bleu = float(best_valid_payload.get("bleu", -1.0))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            best_valid_bleu = -1.0

    run_config = {
        "data_dir": str(args.data_dir),
        "encoder_model_name": args.encoder_model_name,
        "decoder_model_name": args.decoder_model_name,
        "resume_from_checkpoint": str(resolved_resume_checkpoint) if resolved_resume_checkpoint is not None else None,
        "output_dir": str(args.output_dir),
        "requested_device": requested_device,
        "device": str(device),
        "mixed_precision": mixed_precision_config["mode"],
        "tensorboard_enabled": args.tensorboard,
        "tensorboard_log_dir": str(tensorboard_log_dir) if tensorboard_log_dir is not None else None,
        "tensorboard_step_interval": args.tensorboard_step_interval,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "training_evaluation_enabled": False,
        "run_final_test": args.run_final_test,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "max_generation_length": args.max_generation_length,
        "num_beams": args.num_beams,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "num_workers": effective_num_workers,
        "pin_memory": pin_memory,
        "cpu_threads": runtime_config.get("cpu_threads"),
        "cpu_interop_threads": runtime_config.get("cpu_interop_threads"),
        "runtime_profile": runtime_config.get("runtime_profile"),
        "active_gpu_python_pids": runtime_config.get("active_gpu_python_pids"),
        "mkldnn_enabled": runtime_config.get("mkldnn_enabled"),
        "tokenizer_parallelism": runtime_config.get("tokenizer_parallelism"),
        "cuda_available": runtime_config.get("cuda_available"),
        "cuda_device_count": runtime_config.get("cuda_device_count"),
        "cuda_device_name": runtime_config.get("cuda_device_name"),
        "cuda_device_capability": runtime_config.get("cuda_device_capability"),
        "cuda_tf32_enabled": runtime_config.get("cuda_tf32_enabled"),
        "cudnn_benchmark": runtime_config.get("cudnn_benchmark"),
        "float32_matmul_precision": runtime_config.get("float32_matmul_precision"),
        "seed": args.seed,
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "test_samples": len(test_df) if test_df is not None else 0,
        "resumed_training_state": resumed_training_state is not None,
        "start_epoch": start_epoch,
        "starting_global_step": global_step,
    }
    save_json(run_config, args.output_dir / "run_config.json")
    if tensorboard_writer is not None:
        tensorboard_writer.add_text("run_config/json", json.dumps(run_config, ensure_ascii=False, indent=2), 0)

    print(f"Using device: {device}")
    if resolved_resume_checkpoint is not None:
        print(f"Resuming model weights from: {resolved_resume_checkpoint}")
    if resumed_training_state is not None:
        print(
            "Resuming optimizer/scheduler state: "
            f"start_epoch={start_epoch} global_step={global_step} best_valid_bleu={best_valid_bleu:.4f}"
        )
    if device.type == "cuda":
        print(
            "CUDA runtime: "
            f"profile={runtime_config['runtime_profile']} "
            f"gpu={runtime_config['cuda_device_name']} "
            f"capability={runtime_config['cuda_device_capability']} "
            f"workers={runtime_config['num_workers']} "
            f"pin_memory={runtime_config['pin_memory']} "
            f"tf32={runtime_config['cuda_tf32_enabled']} "
            f"cudnn_benchmark={runtime_config['cudnn_benchmark']} "
            f"matmul_precision={runtime_config['float32_matmul_precision']} "
            f"amp={mixed_precision_config['mode']}"
        )
    else:
        print(
            "CPU runtime: "
            f"profile={runtime_config['runtime_profile']} "
            f"threads={runtime_config['cpu_threads']} "
            f"interop_threads={runtime_config['cpu_interop_threads']} "
            f"workers={runtime_config['num_workers']} "
            f"mkldnn={runtime_config['mkldnn_enabled']} "
            f"tokenizers_parallelism={runtime_config['tokenizer_parallelism']}"
        )
    if device.type == "cpu" and runtime_config["active_gpu_python_pids"]:
        print(f"Detected active Python GPU process(es): {runtime_config['active_gpu_python_pids']}")
    print(f"Train/valid/test sizes: {len(train_df)}/{len(valid_df)}/{len(test_df) if test_df is not None else 0}")
    if args.eval_steps > 0:
        print("Ignoring --eval-steps because training-time evaluation is disabled.")
    if args.save_steps > 0:
        print("Ignoring --save-steps because the script now saves only last_checkpoint at epoch end.")
    if not args.run_final_test:
        print("Final test evaluation is disabled. Use --run-final-test to enable it.")
    if tensorboard_log_dir is not None:
        print(f"TensorBoard log dir: {tensorboard_log_dir}")

    history: list[dict[str, object]] = []
    last_checkpoint_dir = args.output_dir / "last_checkpoint"
    last_checkpoint_pointer_path = args.output_dir / LAST_CHECKPOINT_POINTER_FILE

    def persist_history() -> None:
        save_json({"history": history}, args.output_dir / "training_history.json")

    def save_last_checkpoint(resume_epoch: int, checkpoint_step: int, reason: str) -> None:
        save_training_checkpoint(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            output_dir=last_checkpoint_dir,
            resume_epoch=resume_epoch,
            global_step=checkpoint_step,
            best_valid_bleu=best_valid_bleu,
        )
        write_checkpoint_pointer(last_checkpoint_pointer_path, last_checkpoint_dir)
        persist_history()
        print(f"Saved last checkpoint to {last_checkpoint_dir} ({reason}, global_step={checkpoint_step})")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            train_loss, global_step = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                epoch,
                args.epochs,
                args.gradient_accumulation_steps,
                mixed_precision_config["dtype"],
                grad_scaler,
                tensorboard_writer,
                args.tensorboard_step_interval,
                global_step,
                None,
            )
            history.append(
                {
                    "type": "epoch_end",
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": train_loss,
                }
            )
            persist_history()
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("epoch/train_loss", train_loss, epoch)
                tensorboard_writer.add_scalar("epoch/learning_rate", float(scheduler.get_last_lr()[0]), epoch)
            print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f}")
            save_last_checkpoint(epoch + 1, global_step, f"epoch {epoch} end")

        persist_history()

        if args.run_final_test and test_loader is not None:
            test_loss, test_metrics = evaluate(
                model,
                tokenizer,
                test_loader,
                device,
                "test",
                args.max_generation_length,
                args.num_beams,
                args.no_repeat_ngram_size,
                mixed_precision_config["dtype"],
            )
            test_payload = {
                "loss": test_loss,
                "bleu": test_metrics["bleu"],
                "exact_match": test_metrics["exact_match"],
                "samples": test_metrics["samples"],
            }
            save_json(test_payload, args.output_dir / "test_metrics.json")
            log_test_to_tensorboard(tensorboard_writer, test_payload)
            print(
                f"Test | loss={test_loss:.4f} bleu={test_metrics['bleu']:.4f} "
                f"exact_match={test_metrics['exact_match']:.4f}"
            )
    finally:
        if tensorboard_writer is not None:
            tensorboard_writer.flush()
            tensorboard_writer.close()


if __name__ == "__main__":
    main()
