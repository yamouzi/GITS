# GITS 

Individual tree instance segmentation from aerial LiDAR point clouds



```
.
├── LICENSE
├── README.md
├── assets/
│   └── gcm_overview.{png,svg,pdf}
└── Code/
    ├── train.py / train_ddp.py
    ├── eval.py / inference.py
    ├── preprocess_tree_data.py / split_dataset.py
    ├── test_geometry_branch.py
    ├── conf/
    ├── torch_points3d/
    └── ...
```

## Environment

```bash
conda create -n GITS python=3.8
conda activate GITS
cd Code
pip install -r requirements.txt
```

MinkowskiEngine 0.5.4, PyTorch 1.9.0 (cu111), torch-geometric 1.7.2 and torch-scatter are required (see `Code/requirements.txt` and `Code/environment.yml`).

## Data

The model is trained/evaluated on aerial LiDAR individual-tree segmentation datasets such as **AerialTrees** and **FOR-instance**.

Before training, update the dataset paths in:

- `Code/conf/data/instance_seg/tree_instance_loader.yaml` (`dataroot`)
- `Code/conf/eval.yaml` (`checkpoint_dir`)
- `Code/preprocess_tree_data.py` (`DEFAULT_DATA_ROOT`)


## License

This project is released under the MIT License (see `LICENSE`).
