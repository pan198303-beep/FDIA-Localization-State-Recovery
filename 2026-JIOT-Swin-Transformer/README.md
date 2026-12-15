# Swin Transformer for FDIA detection and recovery

Research scripts associated with M. Sun, H. Pan, J. Lai, C. Na, and H. Li, [Cyber-Attack Resilience in Smart Grids: A Swin Transformer-Based FDIA Detection and Recovery Framework](https://doi.org/10.1109/JIOT.2025.3646214), *IEEE Internet of Things Journal*, vol. 13, no. 5, March 2026.

**Scope.** This source-only release includes localization scripts for four systems and a recovery example for IEEE 118 only. The original datasets, data generation pipeline and pretrained weights are not included. The scripts have been checked for syntax and local imports only. They have not been run end to end for this release. Results from the paper cannot be reproduced from this package alone.

## Setup

Use a dedicated Python environment. Install PyTorch and PyTorch Geometric compatible with your platform. From this directory run `python -m pip install -r requirements.txt`. Dependencies are inferred from imports. Original versions are unverified.

## Inputs and entry points

Place the CSV inputs in the corresponding system directory. Run each script from that directory, keeping its own model subdirectory. For example, run `cd IEEE14` followed by `python EST14.py`. Keep copies of output reports before rerunning scripts as filenames may be reused.

| Directory | Script | Task | Required CSV files |
|---|---|---|---|
| IEEE14 | EST14.py | Localization | 受到攻击的14节点（弱）.csv |
| IEEE39 | EST39.py | Localization | 39节点（中等2000）.csv |
| IEEE118 | EST.py | Localization | 118节点（弱2000）.csv |
| IEEE118 | recovery118.py | Localization and recovery | 受到攻击的118节点.csv and 未受到攻击的118节点.csv |
| IEEE300 | EST300.py | Localization | 300弱-12000.csv |
| IEEE300 | noise_experiment300.py | Optional measurement noise | 300弱-12000.csv |

CSV columns are accessed by position. Check feature order, label columns and bus indexing against the loading function before using your data. Recovery requires matching clean and attacked observations.

## Implementation notes

- Keep the system-specific model files separate. Both 300-bus imports were updated to model.modelsEST300. The legacy noise118.py in IEEE300 uses 300-bus column slices.
- The recovery and noise entry points were renamed for portability. Training settings are preserved and may differ from the published runs. EST300.py defaults to one epoch. Noise is disabled by default in noise_experiment300.py.
- Review the 300-bus feature layout before interpreting results. Four blocks of 300 measurements are concatenated and reshaped directly to 300 by 4. This does not group the four measurements of each bus together. The original operation is preserved for inspection.

Please cite the linked article when using this work.
