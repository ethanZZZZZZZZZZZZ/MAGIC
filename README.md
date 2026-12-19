# MAGIC

**Modality-Aware Gradient Regularization for Incremental Classification with Missing Modalities in Remote Sensing Images**

MAGIC learns new land-cover classes from hyperspectral imagery (HSI) and LiDAR. Each observation has both sensors, only HSI, or only LiDAR. A shared Vision Transformer selects a fixed pool of key and value experts according to the available sensors. Each token activates two of the four experts in its pool.

## Quick start

The experiments used Linux, Python 3.9.23, PyTorch 2.5.1 with CUDA 12.1, and a single RTX 3090 per run. The model uses a seeded, randomly initialized backbone. No pretrained checkpoint is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run commands from the repository root. The unit tests need no dataset. For a quick end-to-end check, prepare the Houston2013 files listed below and run

```bash
python main.py --config configs/houston2013.json --case 50_both --device cuda:0 --smoke
```

The smoke test limits training to two updates per stage and evaluates a small subset. It writes to a separate `smoke/` directory. Omit `--smoke` to run the full experiment.

## Datasets

| Dataset | Configuration | HSI + LiDAR bands | Classes per stage |
| --- | --- | --- | --- |
| Houston2013 | `configs/houston2013.json` | 144 + 1 | 6 + 3 + 3 + 3 |
| Houston2018 | `configs/houston2018.json` | 50 + 1 | 11 + 3 + 3 + 3 |
| MUUFL Gulfport | `configs/muufl.json` | 64 + 1 | 5 + 2 + 2 + 2 |

Data and trained weights are excluded. Place the files under the following directories, or point `--data-root` to the directory containing the files for one dataset. Relative paths resolve from the repository root.

```text
data/
  houston2013/
    train_patches.npy     train_labels.npy
    test_patches.npy      test_labels.npy
  houston2018/
    houston_hsi.mat       houston_lidar.mat
    houston_gt.mat        houston_index.mat
  muufl/
    HSI_data.mat          LiDAR_data.mat
    train_labels.mat      test_labels.mat
```

- **Houston2013.** The input arrays contain 2,250 training patches and 12,779 test patches. Each patch is a float32 array of shape `(11, 11, 145)` scaled to [0, 1], with LiDAR last. The label arrays are one-dimensional integers in 1–15. Keep the supplied row order. Pixel coordinates are unavailable in this format, so spatial separation cannot be verified.
- **Houston2018.** The 2018 DFC release uses a 2017 acquisition. The reader retains the internal identifier `houston2017`. The sensor and ground-truth arrays use keys matching the filenames. The index file contains `houston_train` and `houston_test`, each with zero-based row and column coordinates. The supplied split contains 18,750 training and 2,000,160 test locations with no shared centers.
- **MUUFL Gulfport.** The internal identifier is `muffle`. The MAT keys match the filenames. The supplied test map includes the 1,650 labeled training centers, including all 1,350 selected training locations. The evaluation preserves this overlap. Interpret the scores accordingly.

Both MAT readers verify file hashes against the experiment inputs. They normalize each channel across the scene and extract zero-padded 11 × 11 patches. All datasets use the first 150 examples per base class and the first 100 per incremental class in the reader's order. Standardization statistics come from observed base-stage inputs.

## Experiments

Every configuration contains nine named cases. The prefix is the percentage of incomplete observations in each task. The suffix specifies which modality is absent.

| Suffix | Incomplete observations |
| --- | --- |
| `both` | Split evenly between HSI-only and LiDAR-only observations, up to rounding |
| `missing_hsi` | Only LiDAR is available |
| `missing_lidar` | Only HSI is available |

Training and testing use the same rate and condition with independently seeded masks. No observation loses both sensors. The seed is 1993. The `cases` entries record the joint and unimodal regularization weights used for each reported condition. Weights vary across datasets and conditions.

```bash
python main.py --config configs/houston2013.json --case 50_both
python main.py --config configs/houston2018.json --case 70_missing_hsi
python main.py --config configs/muufl.json --case 90_missing_lidar
```

For a different data directory and output location, use

```bash
python main.py --config configs/houston2013.json --case 50_both \
    --data-root /path/to/houston2013 --run /path/to/output --device cuda:0
```

The default output is `runs/<dataset>/<case>/`. An explicit `--run` replaces the dataset directory. Repeat the same command to resume from the last completed stage. Use a separate output root when changing parameters. The configured epoch counts are minimum budgets. Training continues until the monitored training metrics stabilize.

- `config.json` and `masks.npz` record the effective settings and train/test sensor states.
- `stage0.pt` through `stage3.pt` contain resumable checkpoints. Load only trusted checkpoints.
- `stage0.npz` through `stage3.npz` contain sample identifiers, targets, observation states, raw scores and calibrated logits.
- `results.json` contains all-seen evaluation in `stages[i].metrics`. OA, AA, old-class OA, new-class OA and their harmonic mean H use percentages. Cohen's kappa is unscaled. H is undefined at the base stage.

## Code guide

| Component | Location |
| --- | --- |
| CLI, case selection and validation | `main.py`, `magic/runner.py` |
| Input readers and missingness masks | `magic/data/`, `magic/method/observations.py` |
| ViT and token-level KV experts | `magic/models/`, `magic/method/ma_model.py` |
| Historical statistics and pool-level regularization | `magic/method/ma_history.py`, `magic/method/ma_training.py` |
| Stage training, evaluation and checkpointing | `magic/method/trainer.py` |
| Memory selection and Gaussian sampling | `magic/center_replay.py`, `magic/replay_calibration.py` |
| Dual prototypes and score calibration | `magic/multicenter.py`, `magic/soft_prototype_readout.py`, `magic/prototype_calibration.py` |

During training, a complete observation also supervises the two single-sensor views. At inference, each observation follows its available view. The historical regularizer uses paired classification margins and retains cross-expert terms within each pool. The sample memory holds at most 20 records in total. After each incremental stage, class-balanced calibration uses Gaussian pseudo-features and real features to fit a positive scale and a bias per incremental stage. The two prototypes per class remain fixed during calibration.

See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream attributions and license texts.

