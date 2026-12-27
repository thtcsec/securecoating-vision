# Data layout

This folder holds the datasets and local runtime files used by SecureCoating-Vision.

## Tracked in git

```text
data/
├── README.md
├── sample_metadata.csv          # legacy sample metadata; paths below are not the live layout
├── coatingvision_real_test/     # 88-image image-disjoint RGB test split
├── demo_real/                   # dashboard/API demo frames from that test split
├── evaluation/                  # synthetic evaluator fixture
└── test_set/                    # synthetic inference fixtures
```

See the README in each subdirectory for evidence boundaries.

## Present locally, not tracked

```text
data/
├── coatingvision_real_detect/   # local train/val/test copy with labels
├── coating_defects/             # local development images
├── external/                    # downloaded public archives
├── libad/                       # official LIBAD mount, about 4.84 GB
├── quality_history.db           # local SQLite trace store
└── .dataset_catalog_cache.json
```

The official LIBAD release is not stored in git. After accepting the dataset terms, extract it to:

```text
data/libad/LIBAD/
data/libad/splits/
```

Use `scripts/download_libad.py --probe` and [docs/libad_validation_extension.md](../docs/libad_validation_extension.md). The script will not start the download without `--download --accept-license`.

## Not used by the current detector path

`data/raw/`, `data/processed/`, and the thermal/height columns in `sample_metadata.csv` describe an earlier multimodal layout. The current RGB detector reads CoatingVision optical images. Thermal and profilometry remain simulated adapters.
