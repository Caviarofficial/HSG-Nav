"""Test habitat-sim pathfinder for shortest path navigation."""
import sys, numpy as np
import habitat_sim
sys.path.insert(0, "/home/caviar/HSG-Nav")
from train_hm3d import HM3DObjectNavEnv, load_episodes

data_dir = "/home/caviar/habitat_data/datasets/objectnav/hm3d_example/v1"
episodes = load_episodes(f"{data_dir}/val/val.json.gz")

scene_dir = "/home/caviar/habitat_data/versioned_data/hm3d-0.2/hm3d/example/00861-GLAQ4DNUx5U"
env = HM3DObjectNavEnv(
    scene_glb=f"{scene_dir}/GLAQ4DNUx5U.basis.glb",
    semantic_glb=f"{scene_dir}/GLAQ4DNUx5U.semantic.glb",
    semantic_txt=f"{scene_dir}/GLAQ4DNUx5U.semantic.txt",
    episodes=episodes, frame_height=64, frame_width=64, max_episode_steps=500)

obs = env.reset()
print(f"Goal: {env.goal_cat}, dist: {env._distance_to_goal():.2f}m")

# Check if pathfinder is available
pf = env.sim.pathfinder
print(f"Pathfinder loaded: {pf.is_loaded}")
print(f"Nav mesh area: {pf.navigable_area:.2f} m^2")

# Find shortest path
start = env.sim.get_agent(0).get_state().position
goal = np.array(env.current_episode["goals"][0]["position"])
print(f"Start: {start}")
print(f"Goal: {goal}")

path = habitat_sim.ShortestPath()
path.requested_start = start
path.requested_end = goal
found = pf.find_path(path)
print(f"Path found: {found}, geodesic_distance={path.geodesic_distance:.2f}m, {len(path.points)} waypoints")

if len(path.points) > 0:
    for i, pt in enumerate(path.points[:5]):
        print(f"  Waypoint {i}: [{pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f}]")
    if len(path.points) > 5:
        print(f"  ... ({len(path.points)} total)")

# Try navigating along the path using ShortestPathFollower
import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis

# Simple waypoint following
print("\nNavigating along path...")
for wp_idx in range(1, min(len(path.points), 20)):
    target = path.points[wp_idx]
    for step in range(20):
        agent_pos = env.sim.get_agent(0).get_state().position
        dist_to_wp = np.linalg.norm(agent_pos - target)
        if dist_to_wp < 0.3:
            break
        # Compute action: turn toward target then forward
        dx = target[0] - agent_pos[0]
        dz = target[2] - agent_pos[2]
        target_angle = np.arctan2(dx, dz)

        rot = env.sim.get_agent(0).get_state().rotation
        fwd_local = np.quaternion(0, 0, 0, -1)
        fwd_world = rot * fwd_local * np.conjugate(rot)
        current_angle = np.arctan2(fwd_world.x, fwd_world.z)

        angle_diff = target_angle - current_angle
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi

        if abs(angle_diff) > 0.3:
            action = 2 if angle_diff > 0 else 3
        else:
            action = 1
        obs, r, done, info = env.step(action)
        if done:
            break
    if done:
        break

final_dist = env._distance_to_goal()
print(f"After following path: dist={final_dist:.2f}m, steps={env.step_count}")
print(f"Success: {env._check_success()}")

env.close()
