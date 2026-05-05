# NAVDream Dataset Packages

NAVDream is distributed separately from this code repository because the image
benchmark is large and is derived from NAVSIM/OpenScene/nuPlan source scenes.

## Available Downloads

- Sample package: <https://kaggle.com/datasets/221beef1a336dde613013aac9029bf8b7aaa070c843f9b1473833f26f6c997eb>
- Full package: upload in progress; this document will be updated with the final
  URL when it is available.

## Package Layout

Each package has the same top-level layout:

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

The `benchmark/` tree stores one source image and the appearance-transformed
images for each camera view. Public appearance filenames include:

- `carla_toy_like.jpg`
- `dappled_light.jpg`
- `dawn_sunrise.jpg`
- `digital_noise.jpg`
- `dusk_sunset.jpg`
- `heavy_rain.jpg`
- `heavy_snow.jpg`
- `light_dust.jpg`
- `motion_blur.jpg`
- `vintage_photo.jpg`

The source image keeps its original image filename under each view directory.

## Using The Dataset

Set `NAVDREAM_BENCHMARK_ROOT` to the `benchmark/` directory:

```bash
export NAVDREAM_BENCHMARK_ROOT="/path/to/navdream/benchmark"
```

For quick visual inspection without NAVSIM, open:

```text
tutorial/navdream_dataset_browser.ipynb
```

The notebook implements a minimal dataset class. Each item corresponds to one
`log_name/token` sample and returns the three camera views in `L0`, `F0`, `R0`
order. It also supports retrieving a sample by token.

## License And Provenance

The generated benchmark images are derived from NAVSIM/OpenScene/nuPlan source
scenes. Use and redistribution are subject to the applicable upstream dataset
terms. Code in this repository follows the repository license unless a source
file states otherwise.
