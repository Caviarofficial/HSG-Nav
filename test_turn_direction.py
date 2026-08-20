"""Determine exact heading change for turn_left and turn_right actions."""
import sys, numpy as np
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

def get_heading():
    rot = env.sim.get_agent(0).get_state().rotation
    fwd_q = np.quaternion(0, 0, 0, -1)
    fwd_w = rot * fwd_q * np.conjugate(rot)
    return np.arctan2(fwd_w.x, fwd_w.z)

print("Initial heading:", np.degrees(get_heading()))

# Test turn_left (action 2)
h_before = get_heading()
env.step(2)  # turn_left
h_after = get_heading()
diff = (h_after - h_before + np.pi) % (2*np.pi) - np.pi
print(f"After turn_left:  heading {np.degrees(h_before):.1f} -> {np.degrees(h_after):.1f}, change = {np.degrees(diff):.1f} deg")

# Test turn_right (action 3)
h_before = get_heading()
env.step(3)  # turn_right
h_after = get_heading()
diff = (h_after - h_before + np.pi) % (2*np.pi) - np.pi
print(f"After turn_right: heading {np.degrees(h_before):.1f} -> {np.degrees(h_after):.1f}, change = {np.degrees(diff):.1f} deg")

# Do several more to confirm
print("\n5x turn_left:")
for i in range(5):
    h_before = get_heading()
    env.step(2)
    h_after = get_heading()
    diff = (h_after - h_before + np.pi) % (2*np.pi) - np.pi
    print(f"  {np.degrees(h_before):.1f} -> {np.degrees(h_after):.1f}, change = {np.degrees(diff):.1f}")

print("\n5x turn_right:")
for i in range(5):
    h_before = get_heading()
    env.step(3)
    h_after = get_heading()
    diff = (h_after - h_before + np.pi) % (2*np.pi) - np.pi
    print(f"  {np.degrees(h_before):.1f} -> {np.degrees(h_after):.1f}, change = {np.degrees(diff):.1f}")

# Now test the navigation logic:
# If target is to the RIGHT of agent (positive angle_diff), which action should we use?
print("\n--- Navigation logic test ---")
goal = np.array(env.current_episode["goals"][0]["position"])
agent_pos = env.sim.get_agent(0).get_state().position
dx = goal[0] - agent_pos[0]
dz = goal[2] - agent_pos[2]
target_angle = np.arctan2(dx, dz)
current_angle = get_heading()
angle_diff = target_angle - current_angle
angle_diff = (angle_diff + np.pi) % (2*np.pi) - np.pi
print(f"Target angle: {np.degrees(target_angle):.1f}, Current: {np.degrees(current_angle):.1f}")
print(f"angle_diff = {np.degrees(angle_diff):.1f}")
print("If turn_left INCREASES heading: positive diff -> need turn_left (action 2)")
print("If turn_left DECREASES heading: positive diff -> need turn_right (action 3)")

env.close()
