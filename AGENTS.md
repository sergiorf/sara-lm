# Sara LM contributor instructions

## Project scope

- Sara LM is a standalone language model trained from scratch on local hardware for use by engineering design applications. Its initial focus is electronics, digital signal processing, communications, and RF.
- The verified baseline is the 12.6M-parameter decoder-only pilot with a 512-token context. Use measured throughput, memory use, and engineering evaluation results to guide experiments in the 50–100M range.

## Repository and local data

- Read [README.md](README.md) for environment setup and pilot commands. Use the repository's `.venv` and Python 3.14 for local checks.
- `prepare.py` samples the corpus and builds the tokenizer, token files, and manifest. `train.py` trains and evaluates the model and manages checkpoints. `requirements-corpus.txt` pins the corpus tooling.
- Treat `C:\Training` as a read-only local input. Keep source documents, derived token files, tokenizer artifacts, and checkpoints local. Write generated artifacts under the git-ignored `runs/` directory and use a fresh output path for each experiment.
- Split engineering documents by source before fitting the tokenizer or preparing training tokens. Keep sampling reproducible and record the source set and token count for each split.

## Training and verification

- Use PyTorch `xpu` with FP32 as the verified baseline for the Intel Arc 140V. Treat CPU runs as separate experiments and label the device and precision in results.
- Keep the current indexed token lookup unless a replacement passes multiple training steps on the Arc 140V. The original dense embedding backward path failed on this GPU.
- After Python changes, run `.\.venv\Scripts\python.exe -m py_compile prepare.py train.py`. For changes to corpus preparation, verify that source sets are disjoint and token file sizes match the manifest.
- For changes to training, benchmark a short run with a fresh checkpoint, then resume it in a separate invocation. Check restored step, optimizer and sampler state, and held-out loss. The `--steps` argument is the total target step count.
- Report throughput after warmup and identify how memory was measured. Use compiler- or simulator-checked engineering tasks, such as short HDL or SPICE completions, when evaluating domain capability. Use held-out next-token loss to track language modeling.
