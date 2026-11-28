# Sara LM

Sara LM is a standalone language model trained locally from scratch for engineering design applications. Its initial domains are electronics, digital signal processing, communications, and RF.

The pilot is a decoder-only Transformer with about 12.6 million parameters, a 512-token context, and an 8,192-token byte-level BPE vocabulary. The verified run uses FP32 on the Intel Arc 140V. It measures whether the training pipeline runs on the laptop and how much compute it needs. Engineering task accuracy requires a separate evaluation.

## Run the pilot on Windows

Run these commands from the repository root with Python 3.14 and a compatible Intel Arc graphics driver.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/xpu torch==2.15.0+xpu
.\.venv\Scripts\python.exe -m pip install -r requirements-corpus.txt
.\.venv\Scripts\python.exe prepare.py --source C:\Training --out runs\corpus
.\.venv\Scripts\python.exe train.py --corpus runs\corpus --checkpoint runs\pilot\checkpoint.pt --steps 8
.\.venv\Scripts\python.exe train.py --corpus runs\corpus --checkpoint runs\pilot\checkpoint.pt --steps 40 --resume
```

Use a new corpus output directory when regenerating the sample. To run on CPU, pass `--device cpu` and choose a fresh checkpoint path for the CPU run.

Preparation samples engineering PDF text and rows from FineMath and FineWebEdu Parquet shards. Two engineering PDF files are held out from tokenizer fitting and training. The corpus manifest records sources and token counts. The prepared corpus, tokenizer, checkpoints, and metrics stay under the git-ignored `runs/` directory in this workflow.

The trainer saves its model, optimizer state, and sampler state after each invocation. It reports next-token loss on a fixed sample from the held-out documents. Throughput excludes up to four warmup steps, evaluation, and checkpoint writing. GPU memory is PyTorch's peak allocated XPU memory. Windows physical memory usage is sampled after each training step and includes the rest of the system.
