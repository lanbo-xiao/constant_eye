# Tutorial

This directory contains lightweight NAVDream inspection and visualization tools:

- `navdream_dataset_browser.ipynb`
- `tutorial_visualization.ipynb`
- `vis_navdream_pca.py`
- `vis_navdream_tsne.py`
- `vis_navdream_attention_map.py`

The notebook reads the released `benchmark/` directory directly. It does not
require NAVSIM and can retrieve the `L0`, `F0`, and `R0` camera views for a
given `log_name/token`.

The official NAVSIM visualization notebook is kept as
`tutorial_visualization.ipynb` for users who want to inspect standard NAVSIM
scene, camera, LiDAR, and BEV visualizations.

The PCA and t-SNE scripts can read either an image directory or a fixed
`log_name/token/camera` slice from the NAVDream layout. The attention-map script
uses NAVSIM agent configs and replaces the current scene images with the chosen
NAVDream appearance before running the model.
