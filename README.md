# HSG-Nav: Escaping Geometric Traps in Object-Goal Navigation via Rescan-and-Displace Recovery

This is the official implementation of:

> **HSG-Nav: Escaping Geometric Traps in Object-Goal Navigation via Rescan-and-Displace Recovery**  
> Yuqiang Wu  
> Engineering Applications of Artificial Intelligence (Under Review)

## Overview

Modular object-goal navigation systems suffer from **geometric trapping**: agents oscillate in narrow passages or cluttered regions until timeout. HSG-Nav introduces a plug-in *rescan-and-displace* recovery module that:

1. **Detects stalls** via displacement monitoring (< 2.5 cells / 25 steps)
2. **Performs 360-degree panoramic rescan** to refresh spatial context
3. **Selects escape direction** via confidence-cascading fusion of CLIP, scene-graph co-occurrence, and information gain
4. **Displaces the agent** along an obstacle-safe direction

The module requires no retraining, adds <50 ms/step amortized latency, and transfers across backbone architectures.

### Key Results

- Recovery transforms SR from 14.7% to 44-56% (+30-41 pp) across 36 unseen HM3D scenes
- Dual-condition evaluation reveals oracle stopping masks direction quality
- Under heuristic stop: cascading outperforms random (+2.3 pp SPL, Wilcoxon p=0.004)
- Confidence-cascading is the only strategy both safe under oracle and beneficial under heuristic stopping
- Portable: +40-44 pp SR on both learned and frontier backbones

![Framework](./docs/overview.jpg)

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.9+ with CUDA
- Habitat-Sim 0.2.x
- Habitat-Lab 0.2.x

### Setup

```bash
# Clone this repository
git clone https://github.com/Caviarofficial/HSG-Nav.git
cd HSG-Nav

# Install dependencies
pip install -r requirements.txt

# Install Habitat (see https://github.com/facebookresearch/habitat-sim)
conda install habitat-sim -c conda-forge -c aihabitat

# Install CLIP
pip install git+https://github.com/openai/CLIP.git
```

### Dataset Setup

1. Download [HM3D](https://aihabitat.org/datasets/hm3d/) scene dataset
2. Download HM3D ObjectNav episodes
3. Organize as:

```
HSG-Nav/
  data/
    scene_datasets/
      hm3d/
        val/
          00800-TEEsavR23oF/
          ...
    datasets/
      objectnav/
        hm3d/
          v2/
            val/
```

## Usage

### Training (Single-Scene)

```bash
python main.py --exp_name hsgnav_single \
    --train_scene 00800-TEEsavR23oF \
    --num_training_frames 500000
```

### Training (Multi-Scene)

```bash
python train_hm3d.py --exp_name hsgnav_multi \
    --num_scenes 12 \
    --num_training_frames 2000000
```

### Evaluation

```bash
# With recovery (cascading fusion)
python test.py --eval 1 \
    --load checkpoints/hsgnav_ppo_v4.pth \
    --recovery cascading \
    --stuck_window 25 --stuck_threshold 2.5 \
    --cascade_tau1 0.15 --cascade_tau2 0.15 \
    --displacement_steps 8

# With recovery (random direction baseline)
python test.py --eval 1 \
    --load checkpoints/hsgnav_ppo_v4.pth \
    --recovery random

# Without recovery (baseline)
python test.py --eval 1 \
    --load checkpoints/hsgnav_ppo_v4.pth \
    --recovery none

# Heuristic stop evaluation
python test.py --eval 1 \
    --load checkpoints/hsgnav_ppo_v4.pth \
    --recovery cascading \
    --stop_mode heuristic
```

### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--recovery` | `cascading` | Recovery strategy: `none`, `random`, `cascading`, `rank`, `ig_only`, `clip_only`, `sg_only`, `linear` |
| `--stuck_window` | `25` | Steps to monitor for stall detection |
| `--stuck_threshold` | `2.5` | Displacement threshold (map cells) |
| `--cascade_tau1` | `0.15` | CLIP confidence threshold |
| `--cascade_tau2` | `0.15` | Scene-graph confidence threshold |
| `--displacement_steps` | `8` | Forward steps during escape |
| `--stop_mode` | `oracle` | Stop condition: `oracle` or `heuristic` |
| `--max_recoveries` | `-1` | Max recoveries per episode (-1 = unlimited) |

## Project Structure

```
HSG-Nav/
├── main.py                 # Training entry point
├── test.py                 # Evaluation entry point
├── train_hm3d.py           # Multi-scene training
├── model.py                # RL policy and semantic mapping networks
├── semantic_mapping.py     # Semantic map construction
├── candidate_generator.py  # Frontier/semantic candidate generation
├── goal_selector.py        # Goal selection with recovery logic
├── local_nav.py            # Local navigation policy
├── arguments.py            # Command-line arguments
├── constants.py            # Constants and hyperparameters
├── agents/                 # Agent implementations
├── algo/                   # PPO algorithm
├── configs/                # Detectron2 configs for semantic segmentation
├── envs/                   # Habitat environment wrappers
├── utils/                  # Utility functions
├── checkpoints/            # Pretrained model weights
└── docs/                   # Documentation and figures
```

## Pretrained Models

| Model | Description | SR (oracle) | Download |
|-------|-------------|-------------|----------|
| `hsgnav_ppo_v4.pth` | Single-scene (00800), best | 55.7% (random) | Included |
| `hsgnav_multiscene_best.pth` | 12-scene, 2M steps | 24.9% (random) | Included |

## Reproducibility

All experiments use:
- HM3D v0.2 val split (36 scenes)
- ObjectNav episodes filtered to 5 categories (bed, chair, plant, toilet, tv_monitor)
- Geodesic range: 1.5-6 m
- Training scene: `00800-TEEsavR23oF`
- CLIP backbone: ViT-B/32 (OpenAI)
- Results are deterministic given checkpoint and episode set

## Citation

```bibtex
@article{wu2026hsgnav,
  title={HSG-Nav: Escaping Geometric Traps in Object-Goal Navigation via Rescan-and-Displace Recovery},
  author={Wu, Yuqiang},
  journal={Engineering Applications of Artificial Intelligence},
  year={2026},
  note={Under Review}
}
```

## Acknowledgements

This project builds upon:
- [SemExp](https://github.com/devendrachaplot/Object-Goal-Navigation) (Chaplot et al., NeurIPS 2020) for the base navigation pipeline
- [Habitat](https://github.com/facebookresearch/habitat-sim) for the simulation environment
- [CLIP](https://github.com/openai/CLIP) (OpenAI) for vision-language features
- [Detectron2](https://github.com/facebookresearch/detectron2/) for semantic segmentation

## License

This project is released under the MIT License. See [LICENSE](./LICENSE) for details.
