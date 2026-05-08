# NAVDream

NAVDream is the paired appearance benchmark used by this repository. It is
stored outside git and plugged into the NAVSIM evaluation stack at runtime.

## Download

NAVDream is hosted on Kaggle:

```text
https://www.kaggle.com/datasets/navdreambenchmark/navdream-benchmark
```

The corresponding KaggleHub handle is:

```text
navdreambenchmark/navdream-benchmark
```

## Layout

Each package contains metadata plus a `benchmark/` directory:

```text
.
├── README.md
├── dataset-metadata.json
├── dataset_manifest.csv
└── benchmark/
    └── <log_name>/
        └── <token>/
            ├── L0/
            ├── F0/
            └── R0/
```

Each camera-view directory stores the original NAVSIM image and the generated
appearance images. Public appearance names include:

```text
carla_toy_like
dappled_light
dawn_sunrise
digital_noise
dusk_sunset
heavy_rain
heavy_snow
light_dust
motion_blur
vintage_photo
```

## Runtime Path

Set the root to the package's `benchmark/` directory:

```bash
export NAVDREAM_BENCHMARK_ROOT="/path/to/navdream/benchmark"
```

The helper below downloads a NAVDream package with KaggleHub:

```bash
python download/download_navdream_kaggle.py --output-dir data/navdream
export NAVDREAM_BENCHMARK_ROOT="data/navdream/benchmark"
```

If KaggleHub returns a zip archive, the helper extracts it by default and prints
the detected `NAVDREAM_BENCHMARK_ROOT`.

The public train/test split aliases are under:

```text
navsim/planning/script/config/common/train_test_split/navdream.yaml
navsim/planning/script/config/common/train_test_split/navdream_test.yaml
navsim/planning/script/config/common/train_test_split/navdream_trainval.yaml
```

## NAVSIM Integration

NAVDream keeps the NAVSIM scene metadata, route, calibration, and labels fixed.
The dataset wrapper only replaces the camera images with paired appearance
images for the same `log_name/token` sample. This logic lives in:

```text
navsim/planning/training/dataset.py
navsim/planning/script/run_pdm_score_navdream_gpu.py
navsim/planning/script/run_navdream_dataset_caching.py
```

`original` uses the source NAVSIM images. Other appearances load
`<appearance>.jpg` from the corresponding `L0`, `F0`, and `R0` folders.

Use the public wrappers for cache construction and evaluation:

```bash
bash scripts/training/run_navdream_cache.sh
bash scripts/evaluation/run_navdream.sh
```

## Visual Checks

The notebook below can inspect the image tree without importing NAVSIM:

```text
tutorial/navdream_dataset_browser.ipynb
```

The `tutorial/` directory also includes lightweight visualization utilities:

```text
tutorial/vis_navdream_pca.py
tutorial/vis_navdream_tsne.py
tutorial/vis_navdream_attention_map.py
```

PCA and t-SNE operate on either an image directory or a fixed
`log_name/token/camera` slice from the NAVDream layout. The attention-map script
uses NAVSIM agent configs and replaces the current scene images with the
requested NAVDream appearance before running the model.
