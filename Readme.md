
````markdown
# MRUF: Multi-granularity Routing with Uncertainty-Aware Fusion

This repository provides the implementation of **MRUF** for multimodal sentiment analysis on CMU-MOSI and CMU-MOSEI under both aligned and unaligned settings.

## 1. Environment

Create a conda environment:

```bash
conda create -n mruf python=3.8 -y
conda activate mruf
````

Install PyTorch according to your CUDA version. For example:

```bash
pip install torch torchvision torchaudio
```

Install other dependencies:

```bash
pip install numpy pandas scikit-learn tqdm easydict transformers pynvml
```

The main packages used in this project include:

```text
python
torch
numpy
pandas
scikit-learn
tqdm
easydict
transformers
pynvml
```

## 2. Dataset Preparation

The project supports two datasets:

```text
CMU-MOSI
CMU-MOSEI
```

Please place the processed feature files under the following directory structure:

```text
MRUF/
├── dataset/
│   ├── MOSI/
│   │   └── Processed/
│   │       ├── aligned_50.pkl
│   │       └── unaligned_50.pkl
│   └── MOSEI/
│       └── Processed/
│           ├── aligned_50.pkl
│           └── unaligned_50.pkl
├── config/
├── trains/
├── train.py
└── run.py
```

The dataset root directory is specified in `config/config.json`:

```json
"dataset_root_dir": "./dataset"
```

The default feature paths are:

```text
MOSI aligned:      ./dataset/MOSI/Processed/aligned_50.pkl
MOSI unaligned:    ./dataset/MOSI/Processed/unaligned_50.pkl
MOSEI aligned:     ./dataset/MOSEI/Processed/aligned_50.pkl
MOSEI unaligned:   ./dataset/MOSEI/Processed/unaligned_50.pkl
```

Each processed `.pkl` file should contain the standard train/valid/test splits and multimodal features, including textual, visual, acoustic features, raw text, sample ids, and regression labels.


````markdown
## 3. BERT Preparation

MRUF uses BERT-based textual features. The BERT model should be prepared before training.

We use `bert-base-uncased`, which can be downloaded from Hugging Face:

```text
https://huggingface.co/google-bert/bert-base-uncased
````

After downloading, place the BERT files under the project root directory:

```text
MRUF/
├── bert-base-uncased/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── vocab.txt
├── config/
├── dataset/
├── trains/
├── train.py
└── run.py
```

The default BERT setting is defined in `config/config.json`:

```json
"use_bert": true,
"use_finetune": true,
"transformers": "bert",
"pretrained": "bert-base-uncased"
```

If the environment has internet access, the model can be loaded automatically from Hugging Face. If running in an offline environment, please download `bert-base-uncased` in advance and place it under the project root directory as shown above.

For offline usage, set the pretrained path in `config/config.json` to the local directory:

```json
"pretrained": "./bert-base-uncased"
```

The textual feature dimension is set to 768.

````

## 4. Training and Testing

All commands should be executed under the project root directory:

```bash
cd MRUF
```

The general command format is:

```bash
python train.py --dataset <mosi|mosei> --aligned/--unaligned --mode <train|test> --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

Checkpoints are saved under:

```text
./pt/<dataset>-aligned/
./pt/<dataset>-unaligned/
```

For example:

```text
./pt/mosi-aligned/best.pth
./pt/mosi-unaligned/best.pth
./pt/mosei-aligned/best.pth
./pt/mosei-unaligned/best.pth
```

### 4.1 CMU-MOSI Aligned

Train MRUF on CMU-MOSI aligned setting:

```bash
python train.py --dataset mosi --aligned --mode train --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

Test MRUF on CMU-MOSI aligned setting:

```bash
python train.py --dataset mosi --aligned --mode test --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

### 4.2 CMU-MOSI Unaligned

Train MRUF on CMU-MOSI unaligned setting:

```bash
python train.py --dataset mosi --unaligned --mode train --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

Test MRUF on CMU-MOSI unaligned setting:

```bash
python train.py --dataset mosi --unaligned --mode test --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

### 4.3 CMU-MOSEI Aligned

Train MRUF on CMU-MOSEI aligned setting:

```bash
python train.py --dataset mosei --aligned --mode train --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

Test MRUF on CMU-MOSEI aligned setting:

```bash
python train.py --dataset mosei --aligned --mode test --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

### 4.4 CMU-MOSEI Unaligned

Train MRUF on CMU-MOSEI unaligned setting:

```bash
python train.py --dataset mosei --unaligned --mode train --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

Test MRUF on CMU-MOSEI unaligned setting:

```bash
python train.py --dataset mosei --unaligned --mode test --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

## 5. Multiple Seeds

To run multiple random seeds, use comma-separated seed values:

```bash
python train.py --dataset mosei --aligned --mode train --gpus 0 --seeds 1111,1112,1113 --config_file config/config.json --verbose 1
```

## 6. GPU Selection

Use `--gpus` to specify the GPU id:

```bash
python train.py --dataset mosi --aligned --mode train --gpus 0 --seeds 1111 --config_file config/config.json --verbose 1
```

For another GPU:

```bash
python train.py --dataset mosi --aligned --mode train --gpus 1 --seeds 1111 --config_file config/config.json --verbose 1
```

## 7. Output Files

The training and testing outputs are saved in the following directories:

```text
./pt/        model checkpoints
./results/   result files
./log/       training and testing logs
```

The best checkpoint is saved as:

```text
best.pth
```

The latest checkpoint is saved as:

```text
latest.pth
```

## 8. Notes

1. Use `--aligned` for temporally aligned multimodal features.
2. Use `--unaligned` for original asynchronous multimodal sequences.
3. Make sure the dataset files match the paths defined in `config/config.json`.
4. Make sure `bert-base-uncased` is available before running the model in an offline environment.
5. Testing should be performed after training so that the corresponding `best.pth` checkpoint exists.

```
```
