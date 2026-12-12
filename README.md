# VISTA-PATH: An interactive foundation model for pathology image segmentation and quantitative analysis in computational pathology

📎 **Paper Link**: <https://www.arxiv.org/abs/2601.16451>

🤗 **Model**: <https://huggingface.co/zhihuanglab/VISTA-PATH>

📊 **Data**: <https://huggingface.co/datasets/zhihuanglab/VISTA-PATH_data>

## 🔥 Overview

VISTA-PATH (Visual Interactive Segmentation and Tissue Analysis for Pathology) is an interactive foundation model for histopathology image segmentation that integrates visual context, textual class prompts, and expert-guided interaction. Pre-trained on over **1.6 million** samples, VISTA-PATH achieves strong segmentation generalization across organs and tissue types, supports efficient **human-in-the-loop** refinement, and enables **clinically interpretable analysis** through survival-associated morphological features.

## 🤖 Model Overview

![overview](figures/overview.png)

Overview of VISTA-PATH model architecture



## 🎬 Demo Video

▶️ **Watch on YouTube**: <https://www.youtube.com/watch?v=yB3e0ElkpFs>

VISTA-PATH supports **human-in-the-loop** refinement by propagating sparse, patch-level bounding-box annotation feedback into whole-slide, pixel-level segmentation. VISTA-PATH is integrated into [TissueLab](https://www.tissuelab.org/). A step-by-step tutorial demonstrating how to perform VISTA-PATH active learning–based segmentation within TissueLab is available [here](https://github.com/zhihuanglab/VISTA-PATH/blob/main/notebook/run_TissueLab_VISTA-PATH.ipynb).

That tutorial runs inside the TissueLab dashboard and therefore needs a TissueLab login. The account is required only for the interactive demo - everything in this repository, including the inference below, runs offline and needs no account or credentials.

<a href="https://github.com/user-attachments/assets/401248f1-c57c-4bca-87d1-cea7d366002d">
  <img src="https://raw.githubusercontent.com/zhihuanglab/VISTA-PATH/main/figures/preview.gif" alt="Demo Preview" width="800">
</a>


## 🚀 Installation

First clone the repo (including the model checkpoint) and cd into the repo

```
git lfs install
git clone https://github.com/zhihuanglab/VISTA-PATH.git
cd VISTA-PATH
git lfs pull
```

Create a new enviroment with anaconda.

```
conda env create -f environment.yml
conda activate VISTA-PATH
```

Or, for a considerably faster install, use [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
source .venv/bin/activate

uv pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
    torch==2.4.0+cu118 torchvision==0.19.0+cu118
uv pip install transformers==4.46.1 tokenizers==0.20.3 huggingface-hub==0.36.2 \
    accelerate==0.26.0 safetensors==0.7.0
uv pip install openslide-python==1.4.6 openslide-bin==4.0.1.2 \
    opencv-python-headless==4.13.0.90 scikit-image==0.26.0 scikit-learn==1.8.0 \
    matplotlib==3.10.8 pillow==12.1.1 scipy==1.17.1 numpy==2.4.3 \
    pandas==2.3.3 albumentations==2.0.8
```

The three commands are kept separate on purpose. uv resolves each package from
the first index that offers it, so pinning everything in one command alongside
`--extra-index-url` makes the resolution fail; splitting them keeps torch on the
PyTorch index and the rest on PyPI without relaxing that safeguard.

Or install the same stack by hand with conda and pip:

```
conda create -n VISTA-PATH python=3.12
conda activate VISTA-PATH

pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
    torch==2.4.0+cu118 torchvision==0.19.0+cu118
pip install transformers==4.46.1 tokenizers==0.20.3 huggingface-hub==0.36.2 \
    accelerate==0.26.0 safetensors==0.7.0
pip install openslide-python==1.4.6 openslide-bin==4.0.1.2 \
    opencv-python-headless==4.13.0.90 scikit-image==0.26.0 scikit-learn==1.8.0 \
    matplotlib==3.10.8 pillow==12.1.1 scipy==1.17.1 numpy==2.4.3 \
    pandas==2.3.3 albumentations==2.0.8
```

### GPU compatibility

The cu118 build of torch is pinned deliberately. It ships kernels for `sm_50`
through `sm_90`, which covers every NVIDIA data-centre and workstation GPU from
Tesla V100 up to H200, and its runtime works on any driver from CUDA 11.8
onwards - newer drivers are backward compatible, so a CUDA 12.x host needs no
adjustment.

Blackwell cards (RTX 50 series, B200; `sm_100`/`sm_120`) are the one exception.
They are not covered by cu118 and need a cu128 build instead:

```
pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0+cu128 torchvision==0.25.0+cu128
```

Note that cu128 wheels drop Volta (`sm_70`), so that build will not run on a
V100. Pick whichever of the two matches your hardware; the rest of the stack is
identical.

The OpenSlide C library comes from the `openslide-bin` wheel — the conda-forge
build fails at import with a libtiff/libjpeg symbol mismatch. Verify the
environment with:

```
python -c "import torch, openslide, transformers; print(torch.__version__, openslide.__library_version__)"
```

`conda env create` has been observed to under-install the pip section; if that
check fails, run the pip commands above inside the activated environment.

PLIP, Mask2Former and SAM are pulled from the HuggingFace Hub on first run.

### Troubleshooting

**`CXXABI_1.3.15 not found`.** On Ubuntu 22.04 the example inference can fail at
import time with

```
RuntimeError: Failed to import transformers.models.clip.modeling_clip because of
the following error (look up to see its traceback):
/lib/x86_64-linux-gnu/libstdc++.so.6: version `CXXABI_1.3.15' not found
```

Nothing is wrong with transformers - it re-raises whatever failed underneath its
lazy import. The real cause is the `libstdc++` named in the path. Several wheels
in this stack (scipy and opencv among them) are built against GCC 13 and need
`CXXABI_1.3.15`, while the `libstdc++` Ubuntu 22.04 ships predates GCC 13 and
does not export it. Check what yours has:

```
strings -a /lib/x86_64-linux-gnu/libstdc++.so.6 | grep -o 'CXXABI_1\.3\.[0-9]*' | sort -uV | tail -1
```

Note that the path in the error is the *system* library, which means the process
did not pick up a newer one. Which fix applies depends on how the environment was
created:

- **conda** - a conda environment carries its own `$CONDA_PREFIX/lib/libstdc++.so.6`
  and that copy wins, so updating it inside the environment is enough:

  ```
  conda install -c conda-forge "libstdcxx-ng>=13"
  ```

  Seeing `/lib/x86_64-linux-gnu/...` rather than `$CONDA_PREFIX/lib/...` in the
  error means either the environment was not active or it has no `libstdcxx-ng`.

- **uv or venv** - these use the system library, so either upgrade it

  ```
  sudo add-apt-repository ppa:ubuntu-toolchain-r/test
  sudo apt update && sudo apt install --only-upgrade libstdc++6
  ```

  or, without root, put a newer one ahead of it on the search path:

  ```
  export LD_LIBRARY_PATH=/path/to/conda/envs/VISTA-PATH/lib:$LD_LIBRARY_PATH
  ```

Confirm the fix with the import that was failing:

```
python -c "from transformers import CLIPModel; import scipy, cv2; print('ok')"
```

Ubuntu 24.04, RHEL 9 and other distributions shipping GCC 13 or newer are not
affected.

## 🧠 Model Download

The VISTA-PATH model can be downloaded from the Hugging Face Hub

```python
from huggingface_hub import snapshot_download
snapshot_download("zhihuanglab/VISTA-PATH", local_dir="./checkpoints")
```

or straight from this repository (the checkpoint is tracked with Git LFS)

```
https://github.com/zhihuanglab/VISTA-PATH/tree/main/checkpoints/pytorch_model.bin
```

## 📊 Data

### Released data

A subset of the VISTA-PATH training data is released on the Hugging Face Hub at
<https://huggingface.co/datasets/zhihuanglab/VISTA-PATH_data>. It covers the
**train split of 9 datasets**:

| Dataset | Image patches | Shards |
| --- | --- | --- |
| AGGC | 90,978 | 69 |
| BRCA | 7,959 | 9 |
| CoCaHis | 302 | 2 |
| DRYAD | 3,343 | 4 |
| DigestPath | 4,949 | 4 |
| Histo-Seg | 1,869 | 2 |
| TIGER_wsibulk | 47,669 | 36 |
| TIGER_wsirois | 1,225 | 3 |
| WSSS4LUAD | 540 | 2 |

131 shards, 237 GiB in total. The data is stored as plain ~2GB tar shards rather
than loose files - 460k individual PNGs run into the Hub's request limits - so
the layout is `<dataset>/{images,masks}_train_NNN.tar`, and `manifest.json` at
the repo root lists every shard with its file count and size.

```python
from huggingface_hub import snapshot_download
snapshot_download("zhihuanglab/VISTA-PATH_data", repo_type="dataset",
                  local_dir="./data", allow_patterns="WSSS4LUAD/*")
```

Drop `allow_patterns` to fetch everything. Each shard carries its own
`<dataset>/` prefix inside the archive, so extract from the directory the shards
were downloaded into and the original tree comes back as
`<dataset>/{images,masks}/train/*.png`:

```
cd data
for f in WSSS4LUAD/*.tar; do tar -xf "$f"; done
```

Masks are single-channel `.png` label maps whose pixel values are class indices,
sharing the filename of the image they belong to - the same format
`inference_bbx.py` expects, described under [Input data format](#input-data-format).

### Pre-processing code

The remaining datasets used in the paper are not redistributed here - download
them from their original providers. `VISTA-PATH_data/` holds the script we used
to convert each of those raw downloads into the `images`/`masks` layout:

```
VISTA-PATH_data/process_<dataset>.py
```

covering BACH, BCNB, DRCO, DROID, DROV, GlaS, HuBMAP, KPIs, KPMP, Lung_seg,
ORCA, PANDA and prostate_gland. Each script reads the raw dataset from
`./datasets/<dataset>/` and writes images to `./data/<dataset>/{images,masks}/`,
so run them from a directory holding both, and adjust the paths at the top of the
script if your download is arranged differently. The scripts are provided as a
record of how the data was prepared rather than as a turn-key pipeline - the raw
layouts differ between providers and may change over time.

`VISTA-PATH_data/process_Visium_lung.py` converts spatial transcriptomics
clusters into a segmentation mask. It takes the k-means clustering of the 8 um
bins of the 10x Genomics Visium HD Human Lung Cancer (FFPE) sample and paints
each bin's cluster id onto a label mask aligned with the full-resolution H&E
image (background 0, clusters 1..k).

## 🔬 Quick Start: Model Inference  

put the checkpoint into the file ./checkpoints

### a. do inference without bbx

A whole-slide example is provided in `./examples/TCGA-COAD` for quick start

```
dataset_name=TCGA-COAD

python3 inference.py \
  --infer_vis_dir ./results/${dataset_name} \
  --checkpoint_file ./checkpoints/pytorch_model.bin \
  --image_dir ./examples/${dataset_name} \
  --class_names "Tumor" "Stroma" \
  --crop_size 2048 \
  --overlap 256 \
  --bbx_random 1
```

`--bbx_random` indicates to use bbx prompts or not, `1` means not using bbx, `0` means using bbx

`--image_dir` runs over every slide in a folder; use `--image_file` for a single slide. Pyramidal WSIs (`.svs`, `.ndpi`, `.mrxs`, `.tif`, `.tiff`) are read lazily through OpenSlide, so they are never loaded at full resolution; `.png`/`.jpg` ROIs are loaded into RAM.

`--crop_size` is in level-0 pixels and sets the field of view the model sees. The default of 1024 assumes 20x input (~0.5 um/px); the example slide is 40x, hence `--crop_size 2048`.

`--infer_vis_dir` saves final outputs. By default only `.jpg` is written, showing the raw image next to the segmentation mask. Add `--save_mask` to also write `.png`, the full-resolution label mask whose pixel values are the `--class_names` indices (starting at 1), and `--save_prob` to write `.npz` probability maps in the format `[class_name]: [probability map]`.


### b. do inference with bbx

Toy examples are provided in `./examples/BRCA` for quick start

```
dataset_name=BRCA

python3 inference_bbx.py \
  --infer_vis_dir ./results/${dataset_name} \
  --json_file ./idx_to_names/${dataset_name}.json \
  --checkpoint_file ./checkpoints/pytorch_model.bin \
  --image_dir ./examples/${dataset_name}/images \
  --mask_dir ./examples/${dataset_name}/masks \
  --bbx_random 0 
```

`--mask_dir` provides bbx prompts

`--json_file` provides class names

### Input data format

No separate preprocessing step is required. `inference.py` takes a slide as it
comes: Otsu tissue detection, sliding-window tiling and resizing to the model's
input size all happen inside the script.

`inference_bbx.py` works on extracted ROIs and needs its prompts in a specific
form:

| Input | Requirement |
| --- | --- |
| `--image_dir` | RGB images, one file per ROI (`.png`/`.jpg`). |
| `--mask_dir` | One label mask per image, same height and width as the image, saved as `.png`. Pixel values are class indices, not colours. A single channel is expected; if an RGB mask is given, only its first channel is read. |
| Pairing | The two directories are listed, sorted independently, and then zipped together by position. Give each mask the same filename as its image. A mismatch that preserves the count will not raise an error - it will silently pair the wrong mask with the wrong image. |
| `--json_file` | A JSON object mapping each index in the mask to a class name, e.g. `{"1": "tumor", "2": "stroma"}`. Only classes present in a given window are prompted. Index `0` is always treated as unprompted background, whatever the mapping calls it, and defaults to `Background` if the mapping omits it. |

The bundled `examples/BRCA` set follows exactly this convention: 1024x1024 RGB
ROIs, `uint8` masks holding values 0-3, and `idx_to_names/BRCA.json` mapping
those indices onto the BCSS class names, where index 0 is `outside_roi` and is
not prompted.

As above, only `.jpg` is written by default — one row per prompted class (image / predicted probability / ground truth) plus a merged row. Add `--save_mask` for the `.png` label mask and `--save_prob` for the `.npz` probability maps.

## 🏋️ Training

`train.py` is the pre-training code for the released checkpoint. It trains on
image/mask pairs in the layout described under [Data](#-data), listed in a CSV.

### 1. Build the training CSV

```
python build_train_csv.py --data_root ./data --json_dir ./idx_to_names --output train.csv
```

`--data_root` holds one folder per dataset, each with
`images/train/` and `masks/train/` (or `images/` and `masks/`) of identically
named files. Each dataset also needs a class map `idx_to_names/<dataset>.json`.
The dataset of a sample
is taken from the folder directly above `masks`, so the folder names must match
the JSON names.

The CSV has one row per (image, class) pair. A class gets a row when its index
is non-zero, is listed in the JSON, and covers at least 30 pixels of the mask:

| Column | Meaning |
| --- | --- |
| `train_img` | Path to the RGB image. |
| `train_mask` | Path to its label mask (pixel values are class indices). |
| `train_idx` | The class index this row trains on. The prompt is `an image of <class name>`. |

[`examples/train_toy.csv`](examples/train_toy.csv) is a toy CSV built from the
bundled `examples/BRCA` images:

```
train_img,train_mask,train_idx
examples/BRCA/images/TCGA-A2-A3XT-DX1_xmin83566_ymin29931_MPP-0-0-0.png,examples/BRCA/masks/TCGA-A2-A3XT-DX1_xmin83566_ymin29931_MPP-0-0-0.png,1
examples/BRCA/images/TCGA-A2-A3XT-DX1_xmin83566_ymin29931_MPP-0-0-0.png,examples/BRCA/masks/TCGA-A2-A3XT-DX1_xmin83566_ymin29931_MPP-0-0-0.png,2
examples/BRCA/images/TCGA-A2-A3XT-DX1_xmin83566_ymin29931_MPP-0-0-0.png,examples/BRCA/masks/TCGA-A2-A3XT-DX1_xmin83566_ymin29931_MPP-0-0-0.png,3
...
```

### 2. Train

```
bash Scripts/train.sh
```

This is the configuration of the released checkpoint: 4 GPUs, a per-device
batch of 32 with 4 gradient-accumulation steps (effective batch 512), 10 epochs,
AdamW with learning rate 1e-4, weight decay 0.01 and 5% linear warm-up, and fp16.
Each sample is a random 512x512 crop with random flips and 90-degree rotations.
The PLIP text encoder stays frozen (`--tune_mode freeze`), and half of the
batches are trained without the box prompt (`--bbx_random 0.5`), so the model
works with text alone or with text and a box.

To check the setup quickly on one GPU with the toy CSV:

```
accelerate launch --num_processes 1 train.py \
    --csv_file examples/train_toy.csv --output_dir ./checkpoints/toy \
    --batch_size 2 --grad_accum_steps 1 --num_epochs 1 --num_workers 2
```

A checkpoint is written to `<output_dir>/checkpoint-<step>/` after every epoch,
and `--resume` continues from the latest one. Its `pytorch_model.bin` can be
passed straight to `inference.py` / `inference_bbx.py` as `--checkpoint_file`.

## 🔧 Fine-tuning

To adapt VISTA-PATH to your own tissue, stain or classes, fine-tune the released
checkpoint instead of training from scratch. `finetune.py` starts from
`checkpoints/pytorch_model.bin` and runs on a single GPU.

### 1. Prepare the data

Use the same layout and CSV as for training (see [Build the training CSV](#1-build-the-training-csv)):

```
my_data/MyDataset/images/train/<name>.png
my_data/MyDataset/masks/train/<name>.png     # pixel value = class index, 0 = unlabelled
idx_to_names/MyDataset.json                  # {"1": "tumor", "2": "stroma", ...}
```

```
python build_train_csv.py --data_root ./my_data --json_dir ./idx_to_names --output MyDataset_train.csv
```

The folder name must match the JSON name. Each class name becomes the prompt
`an image of <class name>`, so use descriptive names (`tumor epithelium` rather
than `class_1`). Reusing a name from [`idx_to_names/`](idx_to_names) starts that
class from what the model already learned. Extract the patches at the
magnification you will run inference at.

### 2. Fine-tune

```
bash Scripts/finetune.sh
```

These are the settings we used to fine-tune the released checkpoint on each
pre-training dataset separately. Those datasets range from about 160 CSV rows (GlaS)
to 840k (PANDA).

| Setting | Value | Note |
| --- | --- | --- |
| GPUs | 1 | |
| Effective batch | 64 (`--batch_size 32 --grad_accum_steps 2`) | Pre-training used 512. If you run out of memory, lower `--batch_size` and raise `--grad_accum_steps` to keep 64. |
| Learning rate | 1e-5, linear decay | Pre-training's 1e-4, scaled linearly to batch 64 and rounded down. |
| Warm-up | 10% of steps | |
| Weight decay | 0.01 | |
| Epochs | 10 | |
| Trainable | Mask2Former image encoder, pixel decoder and transformer decoder, plus the prompt layers | The PLIP text encoder and the SAM box encoder stay frozen. |
| Augmentation | Random 512x512 crops, flips, 90° rotations | |
| Box prompt | Dropped in half of the batches (`--bbx_random 0.5`) | Use `1.0` if you will prompt with text only. |

Without a validation set, training runs all epochs and keeps the last one. It is
saved to `<output_dir>/final/pytorch_model.bin`, which `inference.py` and
`inference_bbx.py` load with `--checkpoint_file`.

### Small datasets

On a small dataset (a few hundred images or fewer), hold out some images to
choose the epoch and stop when the model starts to overfit:

```
accelerate launch --num_processes 1 finetune.py \
    --train_csv MyDataset_train.csv --json_dir ./idx_to_names \
    --output_dir ./checkpoints/finetune_MyDataset \
    --val_fraction 0.2 --num_epochs 30 --early_stopping_patience 5
```

| Option | Effect |
| --- | --- |
| `--val_fraction 0.2` | Holds out 20% of the images, with every class row of an image on the same side. The split is saved as `split_train.csv` / `split_val.csv`. |
| `--val_csv val.csv` | Uses your own validation CSV instead. |
| `--early_stopping_patience 5` | Stops after 5 epochs without a better validation Dice. |
| `--eval_with_box` | Validates with text and box prompts. The default is text only. |
| `--freeze_encoder` | Freezes the Swin image encoder, which cuts the trainable parameters from 69M to 20M. Try it if the model still overfits. |
| `--encoder_lr_scale 0.1` | Trains the image encoder at a tenth of the learning rate instead of freezing it. |

With a validation set, the script evaluates the released weights before
training. It then reports the validation loss and Dice of the target class after
every epoch (`eval_log.csv`) and saves the best epoch to `final/`. Compare that
Dice with the starting value: if fine-tuning does not beat it, the released
checkpoint is the better choice. Each validation sample takes a fixed crop, so
the numbers are comparable across epochs.

Run `python finetune.py --help` for all options.

## 🌟 Acknowledgement

The project was built on top of repositories such as [PLIP](https://github.com/PathologyFoundation/plip) and [SAM](https://github.com/facebookresearch/segment-anything). We thank the authors and developers for their contribution.


## 📖 Publication

```
@misc{liang2026vistapath,
  title        = {VISTA-PATH: An interactive foundation model for pathology image segmentation and quantitative analysis in computational pathology},
  author       = {Liang, Peixian and Li, Songhao and Koga, Shunsuke and Li, Yutong and Alipour, Zahra and Tang, Yucheng and Xu, Daguang and Huang, Zhi},
  year         = {2026},
  eprint       = {2601.16451},
  archivePrefix= {arXiv},
  primaryClass = {cs.CV},
  doi          = {10.48550/arXiv.2601.16451},
}
```




