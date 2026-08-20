"""Quick test to verify SemanticMapper produces meaningful maps."""
import sys
sys.path.insert(0, "/home/caviar/HSG-Nav")

import numpy as np
import habitat_sim
from semantic_mapping import SemanticMapper
from train_hm3d import HM3DObjectNavEnv, load_episodes

# Setup
scene_dir = "/home/caviar/habitat_data/versioned_data/hm3d-0.2/hm3d/example/00861-GLAQ4DNUx5U"
scene_glb = f"{scene_dir}/GLAQ4DNUx5U.basis.glb"
semantic_glb = f"{scene_dir}/GLAQ4DNUx5U.semantic.glb"
semantic_txt = f"{scene_dir}/GLAQ4DNUx5U.semantic.txt"

data_dir = "/home/caviar/habitat_data/datasets/objectnav/hm3d_example/v1"
episodes = load_episodes(f"{data_dir}/train/train.json.gz")

env = HM3DObjectNavEnv(
    scene_glb=scene_glb,
    semantic_glb=semantic_glb,
    semantic_txt=semantic_txt,
    episodes=episodes,
    frame_height=64,
    frame_width=64,
    max_episode_steps=100,
)

mapper = SemanticMapper(
    frame_height=64, frame_width=64, hfov=79,
    camera_height=88, map_resolution=5,
    map_size_cm=240 * 5, num_sem_categories=6,
    vision_range=64, du_scale=1, device="cpu",
)

# Run one episode
obs = env.reset()
mapper.reset()
print(f"Goal: {env.goal_cat} (id={env.goal_cat_id})")

actions = [1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 3, 1]

for i, action in enumerate(actions):
    depth = obs[3]
    sem_cats = obs[4:]

    global_map, agent_pos = mapper.update_vectorized(depth, sem_cats, action=action)
    obs, reward, done, info = env.step(action)

    if i == 0 or i == 9 or i == 19:
        print(f"  Step {i+1}: obstacle={int((global_map[0]>0.5).sum())}, "
              f"explored={int((global_map[1]>0.5).sum())}, "
              f"frontier={int((global_map[5]>0.5).sum())}")

    if done:
        break

# Print map statistics
print(f"\nAfter {min(len(actions), i+1)} steps:")
print(f"  Agent position: {agent_pos}")
print(f"  Obstacle cells: {(global_map[0] > 0.5).sum()}")
print(f"  Explored cells: {(global_map[1] > 0.5).sum()}")
print(f"  Frontier cells: {(global_map[5] > 0.5).sum()}")
print(f"  Visited cells: {(mapper.visit_count > 0).sum()}")

for cat_id in range(6):
    cat_name = list(env.GOAL_CATEGORIES.keys())[cat_id]
    cat_cells = (global_map[8 + cat_id] > 0.5).sum()
    if cat_cells > 0:
        print(f"  {cat_name} cells: {cat_cells}")

# Quality checks
total_nonzero = (global_map != 0).sum()
explored_ratio = (global_map[1] > 0.5).sum() / (mapper.map_size ** 2) * 100
print(f"\n  Total non-zero cells: {total_nonzero}")
print(f"  Map shape: {global_map.shape}")
print(f"  Explored ratio: {explored_ratio:.1f}%")

# Verify explored > obstacle (explored should cover more area)
n_obs = (global_map[0] > 0.5).sum()
n_exp = (global_map[1] > 0.5).sum()
assert n_exp >= n_obs, f"ERROR: explored ({n_exp}) < obstacle ({n_obs})"

if n_exp > 200:
    print("\n  SemanticMapper is working correctly!")
elif n_exp > 50:
    print("\n  SemanticMapper partially working (sparse explored area)")
else:
    print("\n  WARNING: Map too sparse, check projection logic")

env.close()
