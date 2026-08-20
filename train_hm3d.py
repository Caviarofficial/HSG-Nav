"""
HSG-Nav Standalone Training Script for HM3D
Uses habitat-sim directly to run ObjectNav with HSG-Nav modules.
"""
import os
import sys
import time
import json
import gzip
import numpy as np
import torch
import torch.nn as nn
from collections import deque

sys.path.insert(0, "/home/caviar/HSG-Nav")

import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis
from semantic_mapping import SemanticMapper
from local_nav import LocalNavigationPolicy


# ==== ObjectNav Environment using habitat-sim directly ====

class HM3DObjectNavEnv:
    """Minimal ObjectNav environment wrapping habitat-sim."""

    GOAL_CATEGORIES = {
        "chair": 0, "bed": 1, "plant": 2,
        "toilet": 3, "tv_monitor": 4, "sofa": 5,
    }
    NUM_CATEGORIES = 6

    def __init__(self, scene_glb, semantic_glb, semantic_txt,
                 episodes, frame_height=480, frame_width=640,
                 max_episode_steps=500, success_dist=1.0):
        self.scene_glb = scene_glb
        self.semantic_glb = semantic_glb
        self.semantic_txt = semantic_txt
        self.episodes = episodes
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.max_episode_steps = max_episode_steps
        self.success_dist = success_dist

        self._parse_semantic_txt()
        self._init_simulator()
        self.episode_idx = 0
        self.step_count = 0

    def _parse_semantic_txt(self):
        self.obj_id_to_category = {}
        with open(self.semantic_txt, "r") as f:
            f.readline()  # header
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    obj_id = int(parts[0])
                    name = parts[2].strip('"').lower()
                    self.obj_id_to_category[obj_id] = name

    def _get_goal_cat_id(self, obj_name):
        """Map an object name to one of the 6 ObjectNav categories."""
        name = obj_name.lower()
        if "chair" in name and "sofa" not in name:
            return 0
        elif "bed" in name and "stand" not in name:
            return 1
        elif "plant" in name:
            return 2
        elif "toilet" in name and "brush" not in name and "paper" not in name:
            return 3
        elif "tv" in name:
            return 4
        elif "sofa" in name or "couch" in name:
            return 5
        return -1

    def _init_simulator(self):
        backend_cfg = habitat_sim.SimulatorConfiguration()
        backend_cfg.scene_id = self.scene_glb
        backend_cfg.gpu_device_id = 0
        backend_cfg.load_semantic_mesh = True

        rgb_sensor = habitat_sim.CameraSensorSpec()
        rgb_sensor.uuid = "rgb"
        rgb_sensor.sensor_type = habitat_sim.SensorType.COLOR
        rgb_sensor.resolution = [self.frame_height, self.frame_width]
        rgb_sensor.position = [0.0, 0.88, 0.0]
        rgb_sensor.hfov = 79.0

        depth_sensor = habitat_sim.CameraSensorSpec()
        depth_sensor.uuid = "depth"
        depth_sensor.sensor_type = habitat_sim.SensorType.DEPTH
        depth_sensor.resolution = [self.frame_height, self.frame_width]
        depth_sensor.position = [0.0, 0.88, 0.0]
        depth_sensor.hfov = 79.0

        sem_sensor = habitat_sim.CameraSensorSpec()
        sem_sensor.uuid = "semantic"
        sem_sensor.sensor_type = habitat_sim.SensorType.SEMANTIC
        sem_sensor.resolution = [self.frame_height, self.frame_width]
        sem_sensor.position = [0.0, 0.88, 0.0]
        sem_sensor.hfov = 79.0

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = [rgb_sensor, depth_sensor, sem_sensor]
        agent_cfg.height = 0.88
        agent_cfg.radius = 0.18
        agent_cfg.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec(
                "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)),
            "turn_left": habitat_sim.agent.ActionSpec(
                "turn_left", habitat_sim.agent.ActuationSpec(amount=30.0)),
            "turn_right": habitat_sim.agent.ActionSpec(
                "turn_right", habitat_sim.agent.ActuationSpec(amount=30.0)),
        }

        sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])

        mm = habitat_sim.metadata.MetadataMediator(sim_cfg.sim_cfg)
        stm = mm.stage_template_manager
        tmpl = stm.create_new_template(handle=self.scene_glb)
        tmpl.render_asset_handle = self.scene_glb
        tmpl.semantic_asset_handle = self.semantic_glb
        stm.register_template(tmpl, self.scene_glb)
        sim_cfg.metadata_mediator = mm

        self.sim = habitat_sim.Simulator(sim_cfg)

    def _get_semantic_categories(self, semantic_obs):
        """Convert raw semantic IDs to 6-category ObjectNav encoding."""
        cat_map = np.zeros(
            (self.NUM_CATEGORIES, self.frame_height, self.frame_width),
            dtype=np.float32)

        for obj_id in np.unique(semantic_obs):
            if obj_id == 0:
                continue
            if obj_id in self.obj_id_to_category:
                cat_id = self._get_goal_cat_id(self.obj_id_to_category[obj_id])
                if cat_id >= 0:
                    mask = semantic_obs == obj_id
                    cat_map[cat_id][mask] = 1.0

        return cat_map

    def reset(self):
        """Reset to next episode."""
        ep = self.episodes[self.episode_idx % len(self.episodes)]
        self.episode_idx += 1
        self.step_count = 0
        self.current_episode = ep

        agent = self.sim.get_agent(0)
        agent_state = habitat_sim.AgentState()
        agent_state.position = np.array(ep["start_position"])
        agent_state.rotation = np.quaternion(*ep["start_rotation"])
        agent.set_state(agent_state)

        self.goal_cat = ep["object_category"]
        self.goal_cat_id = self.GOAL_CATEGORIES[self.goal_cat]

        obs = self.sim.get_sensor_observations()
        return self._process_obs(obs)

    def _process_obs(self, obs):
        """Process raw observations into model input format."""
        rgb = obs["rgb"][:, :, :3].astype(np.float32) / 255.0
        depth = obs["depth"]
        semantic = obs["semantic"]
        cat_map = self._get_semantic_categories(semantic)

        # Stack: [R, G, B, depth, cat_0, ..., cat_5]
        processed = np.concatenate([
            rgb.transpose(2, 0, 1),  # (3, H, W)
            depth[np.newaxis],       # (1, H, W)
            cat_map,                 # (6, H, W)
        ], axis=0)

        return processed

    def step(self, action):
        """Execute action. Actions: 0=stop, 1=forward, 2=left, 3=right"""
        self.step_count += 1

        if action == 0:  # STOP
            done = True
            success = self._check_success()
            reward = 10.0 if success else -1.0
        else:
            action_names = ["move_forward", "turn_left", "turn_right"]
            self.sim.step(action_names[action - 1])
            done = self.step_count >= self.max_episode_steps
            success = False
            reward = -0.01  # step penalty

        obs = self.sim.get_sensor_observations()
        processed_obs = self._process_obs(obs)

        info = {
            "success": float(success),
            "spl": self._compute_spl() if done else 0.0,
            "distance_to_goal": self._distance_to_goal(),
            "step": self.step_count,
        }

        return processed_obs, reward, done, info

    def _check_success(self):
        """Check if agent is within success_dist of any goal object."""
        agent_pos = self.sim.get_agent(0).get_state().position
        # Simple distance check to episode goal position
        goal_pos = np.array(self.current_episode["goals"][0]["position"])
        dist = np.linalg.norm(agent_pos - goal_pos)
        return dist < self.success_dist

    def _distance_to_goal(self):
        agent_pos = self.sim.get_agent(0).get_state().position
        goal_pos = np.array(self.current_episode["goals"][0]["position"])
        return float(np.linalg.norm(agent_pos - goal_pos))

    def _compute_spl(self):
        """Simplified SPL computation."""
        success = self._check_success()
        if not success:
            return 0.0
        # SPL = Success * (shortest_path / max(path_length, shortest_path))
        optimal_dist = self.current_episode.get("info", {}).get(
            "geodesic_distance", 5.0)
        path_length = self.step_count * 0.25  # approximate
        if path_length < 1e-5:
            return 1.0
        return float(optimal_dist / max(path_length, optimal_dist))

    def get_agent_pose(self):
        """Get agent position and orientation."""
        state = self.sim.get_agent(0).get_state()
        pos = state.position
        # Extract yaw from quaternion
        q = state.rotation
        # Convert quaternion to euler (yaw only)
        import math
        siny_cosp = 2 * (q.w * q.y + q.z * q.x)
        cosy_cosp = 1 - 2 * (q.x * q.x + q.y * q.y)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return np.array([pos[0], pos[1], pos[2]]), yaw

    def close(self):
        self.sim.close()


# ==== Training Loop ====

def load_episodes(path):
    """Load episodes from gzipped JSON."""
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return data["episodes"]


def train(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load episodes
    data_dir = "/home/caviar/habitat_data/datasets/objectnav/hm3d_example/v1"
    train_episodes = load_episodes(f"{data_dir}/train/train.json.gz")
    val_episodes = load_episodes(f"{data_dir}/val/val.json.gz")
    print(f"Train episodes: {len(train_episodes)}, Val episodes: {len(val_episodes)}")

    # Scene paths
    scene_dir = "/home/caviar/habitat_data/versioned_data/hm3d-0.2/hm3d/example/00861-GLAQ4DNUx5U"
    scene_glb = f"{scene_dir}/GLAQ4DNUx5U.basis.glb"
    semantic_glb = f"{scene_dir}/GLAQ4DNUx5U.semantic.glb"
    semantic_txt = f"{scene_dir}/GLAQ4DNUx5U.semantic.txt"

    # Initialize HSG-Nav modules
    from candidate_generator import CandidateSubgoalGenerator
    from goal_selector import HSGNavPolicy, RewardDecomposer

    num_candidates = 8
    num_sem_categories = 6
    map_size = 240  # 2400cm / (5cm * 2)

    # Initialize Semantic Mapper
    frame_h = 64
    frame_w = 64
    mapper = SemanticMapper(
        frame_height=frame_h,
        frame_width=frame_w,
        hfov=79,
        camera_height=88,
        map_resolution=5,
        map_size_cm=map_size * 5,
        num_sem_categories=num_sem_categories,
        vision_range=64,
        du_scale=1,
        device=str(device),
    )

    # Create environment
    env = HM3DObjectNavEnv(
        scene_glb=scene_glb,
        semantic_glb=semantic_glb,
        semantic_txt=semantic_txt,
        episodes=train_episodes,
        frame_height=frame_h,
        frame_width=frame_w,
        max_episode_steps=args.max_steps if hasattr(args, 'max_steps') else 200,
    )

    candidate_gen = CandidateSubgoalGenerator(
        num_candidates=num_candidates,
        map_resolution=5,
        num_sem_categories=num_sem_categories,
        sem_channel_offset=8,
    )

    nc = num_sem_categories + 8
    obs_shape = (nc, map_size, map_size)
    policy = HSGNavPolicy(
        obs_shape=obs_shape,
        num_candidates=num_candidates,
        num_sem_categories=num_sem_categories,
        hidden_size=256,
    ).to(device)

    reward_decomposer = RewardDecomposer(
        alpha=0.3, beta=0.2, gamma=0.2, delta=0.3
    )

    optimizer = torch.optim.Adam(policy.parameters(), lr=2.5e-5, eps=1e-5)

    # Training metrics
    episode_rewards = deque(maxlen=100)
    episode_successes = deque(maxlen=100)
    episode_spls = deque(maxlen=100)

    num_episodes_total = args.num_episodes
    log_interval = 10

    print("\n=== Starting HSG-Nav Training ===")
    print(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")

    for ep_idx in range(num_episodes_total):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        step = 0

        # Reset semantic mapper for new episode
        mapper.reset()
        prev_explored = np.zeros((map_size, map_size))

        # Goal selection interval
        goal_interval = 25
        current_goal = None
        prev_action = None
        local_nav = LocalNavigationPolicy()
        local_nav.reset()

        while not done:
            step += 1

            # Extract depth and semantic from observation
            # obs layout: [R, G, B, depth, sem_cat_0, ..., sem_cat_5]
            depth = obs[3]  # (H, W) in meters
            sem_cats = obs[4:]  # (num_sem_categories, H, W)

            # Get ground-truth pose from simulator
            agent_state = env.sim.get_agent(0).get_state()

            # Update semantic map with depth projection
            local_map, agent_map_pos = mapper.update_vectorized(
                depth, sem_cats,
                agent_position=agent_state.position,
                agent_rotation=agent_state.rotation)
            history_map = mapper.visit_count

            # Select new goal every goal_interval steps
            if step % goal_interval == 1 or current_goal is None:
                candidates, cand_features = candidate_gen.generate_candidates(
                    local_map, agent_map_pos, env.goal_cat_id, history_map)

                # Policy forward pass
                map_input = torch.from_numpy(
                    local_map[np.newaxis]).float().to(device)
                cand_feat_tensor = torch.from_numpy(
                    cand_features[np.newaxis]).float().to(device)

                # Compute orientation ID from agent angle
                agent_angle_deg = np.rad2deg(mapper.agent_angle) % 360
                orientation_id = int(agent_angle_deg / 5) % 72
                extras = torch.tensor(
                    [[orientation_id, env.goal_cat_id]]).to(device)

                with torch.no_grad():
                    value, action_idx, log_prob, _ = policy.act(
                        map_input, cand_feat_tensor, extras)

                selected_idx = action_idx.item()
                current_goal = candidates[selected_idx]

            # Local policy with obstacle avoidance
            nav_action = local_nav.get_action(
                local_map, agent_map_pos, current_goal, mapper.agent_angle)

            # Execute action
            obs, reward, done, info = env.step(nav_action)
            prev_action = nav_action

            # Compute decomposed reward
            curr_explored = local_map[1].copy()
            total_reward, components = reward_decomposer.compute_reward(
                prev_map=prev_explored,
                curr_map=curr_explored,
                prev_pos=agent_map_pos,
                curr_pos=agent_map_pos,
                goal_pos=current_goal,
                goal_cat_id=env.goal_cat_id,
                sem_channels=local_map[8:],
                history_map=history_map,
            )
            prev_explored = curr_explored.copy()

            ep_reward += reward + total_reward

        # Episode done
        episode_rewards.append(ep_reward)
        episode_successes.append(info["success"])
        episode_spls.append(info["spl"])

        if (ep_idx + 1) % log_interval == 0:
            avg_reward = np.mean(episode_rewards)
            avg_success = np.mean(episode_successes) * 100
            avg_spl = np.mean(episode_spls) * 100
            print(f"Episode {ep_idx+1}/{num_episodes_total} | "
                  f"Reward: {avg_reward:.2f} | "
                  f"Success: {avg_success:.1f}% | "
                  f"SPL: {avg_spl:.1f}%")

    # Save model
    save_dir = "/home/caviar/HSG-Nav/checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(policy.state_dict(), f"{save_dir}/hsgnav_hm3d.pth")
    print(f"\nModel saved to {save_dir}/hsgnav_hm3d.pth")

    env.close()
    print("Training complete!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    train(args)
