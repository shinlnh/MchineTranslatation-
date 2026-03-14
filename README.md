# BERT2BERT English-Vietnamese Machine Translation

This repo fine-tunes a `BERT encoder + BERT decoder` model for `en -> vi` translation.

## Dataset

Default dataset path:

```text
F:\AIDataset\NLP\IWSLT2015
```

Download helper:

```powershell
.\venv\Scripts\python.exe download_iwslt2015_en_vi.py
```

Expected files:

```text
iwslt2015-en-vi_train.csv
iwslt2015-en-vi_valid.csv
iwslt2015-en-vi_test.csv
```

Each CSV must contain one source column and one target column. The scripts accept common aliases such as `source_text`, `target_text`, `en`, and `vi`.

## Environment

This project supports both CPU and CUDA.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you want to train or infer on GPU, the virtual environment must contain a CUDA-enabled PyTorch build. If `python -c "import torch; print(torch.cuda.is_available())"` prints `False`, reinstall PyTorch from the official PyTorch CUDA wheel instructions, then reinstall the remaining requirements.

## Train

Basic run:

```powershell
.\venv\Scripts\python.exe train.py
```

Useful examples:

```powershell
.\venv\Scripts\python.exe train.py --gpu
.\venv\Scripts\python.exe train.py --device cuda --cuda-device-id 0
.\venv\Scripts\python.exe train.py --cpu
.\venv\Scripts\python.exe train.py --gpu --tensorboard
.\venv\Scripts\python.exe train.py --cpu-threads 20 --num-workers 5
.\venv\Scripts\python.exe train.py --epochs 5 --train-batch-size 2 --eval-batch-size 2 --gradient-accumulation-steps 4
.\venv\Scripts\python.exe train.py --max-train-samples 512 --max-valid-samples 128 --max-test-samples 128
.\venv\Scripts\python.exe train.py --encoder-model-name google-bert/bert-base-multilingual-cased --decoder-model-name google-bert/bert-base-multilingual-cased
```

Runtime behavior:

- `--device auto` is the default and prefers CUDA when available.
- `--gpu` / `--device cuda` runs the model on NVIDIA CUDA.
- `--cpu` forces the old CPU path.
- PyTorch compute uses all logical CPU threads by default for host-side work.
- DataLoader workers are auto-selected by default.
- CUDA runs enable `pin_memory` automatically.
- TensorBoard logging is enabled by default. Use `--no-tensorboard` to disable it.
- Worker processes are forced to single-thread mode to avoid CPU oversubscription.
- `--dml` is not supported.

Outputs are written to:

```text
outputs\bert2bert-iwslt2015-en-vi
```

Best checkpoint:

```text
outputs\bert2bert-iwslt2015-en-vi\best_model
```

Best-model selection metric: validation `BLEU`.

TensorBoard:

```powershell
.\venv\Scripts\tensorboard.exe --logdir .\outputs\bert2bert-iwslt2015-en-vi\tensorboard
```

The training script logs step loss, learning rate, validation metrics, and a few best/test translation samples.

## Predict

```powershell
.\venv\Scripts\python.exe predict.py --text "I really enjoy studying natural language processing."
.\venv\Scripts\python.exe predict.py --gpu --text "I really enjoy studying natural language processing."
.\venv\Scripts\python.exe predict.py --device cuda --cuda-device-id 0 --text "Machine translation needs both context and fluency."
.\venv\Scripts\python.exe predict.py --cpu-threads 20 --text "Machine translation needs both context and fluency."
```
