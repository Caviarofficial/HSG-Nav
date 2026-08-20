"""
Semantic Mapping module for HSG-Nav on HM3D.
Implements depth-based voxel projection to build a top-down semantic map,
closely following the SemExp Semantic_Mapping pipeline but operating
standalone without the full habitat-lab env wrapper.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


class SemanticMapper:
    """
    Projects RGB-D + semantic observations into a top-down semantic map.

    Pipeline (matching SemExp):
    1. Back-project depth to 3D point cloud using camera intrinsics
    2. Transform to geocentric frame (add camera height)
    3. Splat points into voxel grid (x, y, height_bins)
    4. Sum over height bins to get obstacle/explored channels
    5. Register local map to global via affine transform (F.grid_sample)
    6. Accumulate global map via max-pooling over time
    """

    def __init__(self, frame_height=120, frame_width=160, hfov=79,
                 camera_height=88, map_resolution=5, map_size_cm=2400,
                 num_sem_categories=6, vision_range=64,
                 du_scale=2, exp_pred_threshold=1.0,
                 num_height_bins=5, device="cuda:0"):
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.hfov = hfov
        self.camera_height = camera_height  # in cm
        self.map_resolution = map_resolution  # cm per cell
        self.map_size_cm = map_size_cm
        self.map_size = map_size_cm // map_resolution
        self.num_sem_categories = num_sem_categories
        self.vision_range = vision_range
        self.du_scale = du_scale
        self.exp_pred_threshold = exp_pred_threshold
        self.device = torch.device(device)

        # Height discretization for voxel grid
        self.min_height = 0  # cm, floor level
        self.max_height = 150  # cm, above head
        self.num_height_bins = num_height_bins
        self.height_bin_size = (self.max_height - self.min_height) / num_height_bins

        # Obstacle height range (in bin indices)
        obstacle_min_cm = 25
        obstacle_max_cm = camera_height + 1
        self.obs_min_bin = max(0, int((obstacle_min_cm - self.min_height) / self.height_bin_size))
        self.obs_max_bin = min(num_height_bins, int((obstacle_max_cm - self.min_height) / self.height_bin_size) + 1)

        # Camera intrinsics
        self.fov_rad = np.deg2rad(hfov)
        self.fx = (frame_width / 2.0) / np.tan(self.fov_rad / 2.0)
        self.fy = self.fx
        self.cx = (frame_width - 1.0) / 2.0
        self.cy = (frame_height - 1.0) / 2.0

        # Map channels:
        # 0: obstacle, 1: explored, 2: current_loc, 3: past_loc,
        # 4: goal_map, 5: frontier_map, 6: visited_map, 7: confidence_map,
        # 8..8+num_sem_categories-1: semantic categories
        self.nc = 8 + num_sem_categories

        # Precompute pixel grids for back-projection (after downsampling)
        h_ds = frame_height // du_scale
        w_ds = frame_width // du_scale
        u = np.arange(w_ds).astype(np.float32)
        v = np.arange(h_ds).astype(np.float32)
        self.grid_u, self.grid_v = np.meshgrid(u, v)
        # Scale intrinsics for downsampled resolution
        self.fx_ds = self.fx / du_scale
        self.fy_ds = self.fy / du_scale
        self.cx_ds = self.cx / du_scale
        self.cy_ds = self.cy / du_scale

        self.reset()

    def reset(self):
        """Reset the global map for a new episode."""
        self.global_map = np.zeros(
            (self.nc, self.map_size, self.map_size), dtype=np.float32)
        self.agent_pos_cm = np.array([
            self.map_size_cm / 2.0,
            self.map_size_cm / 2.0
        ])
        self.agent_angle = 0.0  # radians, 0 = facing +x in map frame
        self.visit_count = np.zeros(
            (self.map_size, self.map_size), dtype=np.float32)

    def get_agent_map_pos(self):
        """Get agent position in map cell coordinates."""
        r = int(self.agent_pos_cm[1] / self.map_resolution)
        c = int(self.agent_pos_cm[0] / self.map_resolution)
        r = np.clip(r, 0, self.map_size - 1)
        c = np.clip(c, 0, self.map_size - 1)
        return (r, c)

    def recenter_map(self):
        """Shift the global map so the agent returns to center when near boundary.

        Prevents information loss in large scenes where the agent would otherwise
        walk off the fixed-size map. Triggered when agent is >40% away from center.
        """
        agent_r, agent_c = self.get_agent_map_pos()
        center = self.map_size // 2
        threshold = int(self.map_size * 0.4)

        dr = agent_r - center
        dc = agent_c - center

        if abs(dr) < threshold and abs(dc) < threshold:
            return False

        shift_r = -dr
        shift_c = -dc

        new_map = np.zeros_like(self.global_map)
        new_visit = np.zeros_like(self.visit_count)

        # Compute valid source/dest ranges for the shift
        src_r0 = max(0, -shift_r)
        src_r1 = min(self.map_size, self.map_size - shift_r)
        dst_r0 = max(0, shift_r)
        dst_r1 = min(self.map_size, self.map_size + shift_r)

        src_c0 = max(0, -shift_c)
        src_c1 = min(self.map_size, self.map_size - shift_c)
        dst_c0 = max(0, shift_c)
        dst_c1 = min(self.map_size, self.map_size + shift_c)

        new_map[:, dst_r0:dst_r1, dst_c0:dst_c1] = \
            self.global_map[:, src_r0:src_r1, src_c0:src_c1]
        new_visit[dst_r0:dst_r1, dst_c0:dst_c1] = \
            self.visit_count[src_r0:src_r1, src_c0:src_c1]

        self.global_map = new_map
        self.visit_count = new_visit

        # Update agent_pos_cm to reflect the shift
        self.agent_pos_cm[0] += shift_c * self.map_resolution
        self.agent_pos_cm[1] += shift_r * self.map_resolution
        return True

    def update_agent_pose(self, dx_cm, dy_cm, dtheta_rad):
        """Update agent pose with relative motion."""
        cos_a = np.cos(self.agent_angle)
        sin_a = np.sin(self.agent_angle)
        self.agent_pos_cm[0] += dx_cm * cos_a - dy_cm * sin_a
        self.agent_pos_cm[1] += dx_cm * sin_a + dy_cm * cos_a
        self.agent_angle += dtheta_rad
        self.agent_pos_cm = np.clip(
            self.agent_pos_cm, 0, self.map_size_cm - 1)

    def _backproject_depth(self, depth, semantic_categories):
        """
        Back-project depth to 3D points and compute local BEV maps.

        Uses voxel-based approach: points are binned by height, then
        obstacle = sum over obstacle-height bins, explored = sum over all bins.

        Returns:
            local_obstacle: (vr, vr) float32
            local_explored: (vr, vr) float32
            local_semantic: (num_sem_categories, vr, vr) float32
        """
        ds = self.du_scale
        depth_ds = depth[::ds, ::ds]
        h_ds, w_ds = depth_ds.shape

        # Back-project to camera-frame 3D
        Z = depth_ds * 100.0  # meters -> cm
        X = (self.grid_u - self.cx_ds) * Z / self.fx_ds
        Y = (self.grid_v - self.cy_ds) * Z / self.fy_ds

        # Camera frame: X=right, Y=down, Z=forward
        # Transform to geocentric: x_geo=forward(Z), y_geo=left(-X), z_geo=up(-Y+cam_h)
        points_forward = Z
        points_left = -X
        points_up = -Y + self.camera_height

        # Valid depth mask
        valid = (depth_ds > 0.01) & (depth_ds < 5.0)

        vr = self.vision_range
        res = self.map_resolution

        # Convert to local map coordinates
        # Agent at center of local map (vr/2, vr/2), facing +row direction
        map_r = (points_forward / res + vr / 2.0).astype(np.int32)
        map_c = (points_left / res + vr / 2.0).astype(np.int32)

        in_range = valid & (map_r >= 0) & (map_r < vr) & (map_c >= 0) & (map_c < vr)

        # Height bin assignment
        height_bin = ((points_up - self.min_height) / self.height_bin_size).astype(np.int32)
        valid_height = (height_bin >= 0) & (height_bin < self.num_height_bins)
        in_range_h = in_range & valid_height

        # Voxel grid: (vr, vr, num_height_bins) - count points per voxel
        voxel_grid = np.zeros((vr, vr, self.num_height_bins), dtype=np.float32)
        r_valid = map_r[in_range_h]
        c_valid = map_c[in_range_h]
        h_valid = height_bin[in_range_h]
        np.add.at(voxel_grid, (r_valid, c_valid, h_valid), 1.0)

        # Obstacle: sum over obstacle height bins
        local_obstacle = voxel_grid[:, :, self.obs_min_bin:self.obs_max_bin].sum(axis=2)
        local_obstacle = (local_obstacle > 0).astype(np.float32)

        # Explored: sum over ALL height bins (any point = explored)
        local_explored = voxel_grid.sum(axis=2)
        local_explored = (local_explored >= self.exp_pred_threshold).astype(np.float32)

        # Fill explored area using ray-based fill from agent to depth points
        # This fills the space between agent and observed surfaces
        self._fill_explored_rays(local_explored, map_r, map_c, in_range, vr)

        # Semantic projection
        local_semantic = np.zeros(
            (self.num_sem_categories, vr, vr), dtype=np.float32)
        sem_ds = semantic_categories[:, ::ds, ::ds]
        for cat_id in range(self.num_sem_categories):
            cat_mask = in_range & (sem_ds[cat_id] > 0.5)
            if cat_mask.any():
                cat_r = map_r[cat_mask]
                cat_c = map_c[cat_mask]
                local_semantic[cat_id, cat_r, cat_c] = 1.0

        return local_obstacle, local_explored, local_semantic

    def _fill_explored_rays(self, local_explored, map_r, map_c, valid_mask, vr):
        """
        Fill explored area between agent and depth endpoints using column-wise
        ray marching. For each image column, finds the farthest valid depth
        point and fills all cells along the ray from agent to that point.
        """
        agent_r = vr // 2
        agent_c = vr // 2
        h_ds, w_ds = valid_mask.shape

        # For each column of the depth image, find the farthest valid endpoint
        for col in range(w_ds):
            col_valid = valid_mask[:, col]
            if not col_valid.any():
                continue
            valid_rows = np.where(col_valid)[0]
            # Use the endpoint with max forward distance (smallest row index
            # in image = farthest point since v is flipped)
            farthest_idx = valid_rows[0]
            end_r = map_r[farthest_idx, col]
            end_c = map_c[farthest_idx, col]
            if end_r < 0 or end_r >= vr or end_c < 0 or end_c >= vr:
                end_r = np.clip(end_r, 0, vr - 1)
                end_c = np.clip(end_c, 0, vr - 1)
            num_steps = max(abs(end_r - agent_r), abs(end_c - agent_c))
            if num_steps == 0:
                continue
            rs = np.linspace(agent_r, end_r, num_steps + 1).astype(np.int32)
            cs = np.linspace(agent_c, end_c, num_steps + 1).astype(np.int32)
            np.clip(rs, 0, vr - 1, out=rs)
            np.clip(cs, 0, vr - 1, out=cs)
            local_explored[rs, cs] = 1.0

    def _register_local_to_global(self, local_obs, local_exp, local_sem):
        """
        Register local map to global map using affine transform.
        Uses rotation by agent_angle and translation to agent position.
        Vectorized numpy implementation (no F.grid_sample needed for speed).
        """
        vr = self.vision_range
        agent_r, agent_c = self.get_agent_map_pos()
        cos_a = np.cos(self.agent_angle)
        sin_a = np.sin(self.agent_angle)

        # Build coordinate grid for local map
        lr_grid, lc_grid = np.mgrid[0:vr, 0:vr].astype(np.float32)
        lr_centered = lr_grid - vr / 2.0
        lc_centered = lc_grid - vr / 2.0

        # Rotate and translate to global coordinates
        gr = (lr_centered * cos_a - lc_centered * sin_a + agent_r).astype(np.int32)
        gc = (lr_centered * sin_a + lc_centered * cos_a + agent_c).astype(np.int32)

        valid = (gr >= 0) & (gr < self.map_size) & (gc >= 0) & (gc < self.map_size)

        # Update obstacle (max-pool accumulation)
        obs_mask = valid & (local_obs > 0.5)
        if obs_mask.any():
            self.global_map[0, gr[obs_mask], gc[obs_mask]] = 1.0

        # Update explored
        exp_mask = valid & (local_exp > 0.5)
        if exp_mask.any():
            self.global_map[1, gr[exp_mask], gc[exp_mask]] = 1.0

        # Update semantic channels
        for cat_id in range(self.num_sem_categories):
            cat_mask = valid & (local_sem[cat_id] > 0.5)
            if cat_mask.any():
                self.global_map[8 + cat_id, gr[cat_mask], gc[cat_mask]] = 1.0

    def set_agent_pose_from_sim(self, position, rotation):
        """
        Set mapper agent pose from simulator's ground-truth state.

        Coordinate conventions:
        - habitat-sim world: x=right, y=up, z=backward; camera looks along -z
        - Global map: row increases with world z, col increases with world x
        - agent_angle: heading in the xz plane, used to rotate local map into global

        Args:
            position: np.array [x, y, z] from habitat-sim (y=up)
            rotation: numpy quaternion from habitat-sim
        """
        # Map position: world (x,z) -> map (col, row)
        # Offset so that world origin maps to map center
        x_cm = position[0] * 100.0 + self.map_size_cm / 2.0
        z_cm = position[2] * 100.0 + self.map_size_cm / 2.0
        self.agent_pos_cm[0] = np.clip(x_cm, 0, self.map_size_cm - 1)
        self.agent_pos_cm[1] = np.clip(z_cm, 0, self.map_size_cm - 1)
        # get_agent_map_pos: r = pos_cm[1]/res (z), c = pos_cm[0]/res (x)

        # Extract heading: rotate [0,0,-1] by quaternion to get forward in world
        import quaternion as qt
        fwd_local = np.quaternion(0, 0, 0, -1)
        r_conj = np.conjugate(rotation)
        fwd_world = rotation * fwd_local * r_conj
        fwd_x = fwd_world.x
        fwd_z = fwd_world.z

        # In local map, row=forward, col=left
        # In global map, row=z, col=x
        # agent_angle maps local-forward to global direction
        # forward vector in map coords: (fwd_z, fwd_x) = (dr, dc)
        # So agent_angle = atan2(fwd_x, fwd_z) maps local row to global row
        self.agent_angle = np.arctan2(fwd_x, fwd_z)

    def update_vectorized(self, depth, semantic_categories, action=None,
                          agent_position=None, agent_rotation=None):
        """
        Full map update step (vectorized).

        Args:
            depth: (H, W) depth in meters
            semantic_categories: (num_sem_categories, H, W) binary masks
            action: 1=forward, 2=left, 3=right (for dead-reckoning pose update)
            agent_position: optional ground-truth position from simulator
            agent_rotation: optional ground-truth rotation from simulator

        Returns:
            global_map: (nc, map_size, map_size) updated global map
            agent_map_pos: (row, col) agent position in map
        """
        # Use ground-truth pose if available, else dead-reckoning
        if agent_position is not None and agent_rotation is not None:
            self.set_agent_pose_from_sim(agent_position, agent_rotation)
            self.recenter_map()
        elif action is not None:
            if action == 1:
                self.update_agent_pose(25.0, 0.0, 0.0)
            elif action == 2:
                self.update_agent_pose(0.0, 0.0, np.deg2rad(30))
            elif action == 3:
                self.update_agent_pose(0.0, 0.0, np.deg2rad(-30))

        # Project current observation to local BEV map
        local_obs, local_exp, local_sem = self._backproject_depth(
            depth, semantic_categories)

        # Register local map into global frame
        self._register_local_to_global(local_obs, local_exp, local_sem)

        # Update agent location channels
        agent_r, agent_c = self.get_agent_map_pos()
        self.global_map[3] = np.maximum(
            self.global_map[3], self.global_map[2])
        self.global_map[2] = 0.0
        self.global_map[2, agent_r, agent_c] = 1.0

        # Update visit count and visited channel
        self.visit_count[agent_r, agent_c] += 1
        max_visits = max(self.visit_count.max(), 1.0)
        self.global_map[6] = self.visit_count / max_visits

        # Update frontier map (explored boundary adjacent to unexplored)
        self._update_frontier_map()

        return self.global_map.copy(), (agent_r, agent_c)

    def _update_frontier_map(self):
        """Compute frontier: boundary between explored and unexplored free space."""
        explored = self.global_map[1]
        obstacle = self.global_map[0]

        # Dilate explored by 1 cell
        kernel_size = 3
        pad = kernel_size // 2
        exp_padded = np.pad(explored, pad, mode='constant', constant_values=0)
        dilated = np.zeros_like(explored)
        for dr in range(-pad, pad + 1):
            for dc in range(-pad, pad + 1):
                dilated = np.maximum(
                    dilated,
                    exp_padded[pad + dr:pad + dr + self.map_size,
                               pad + dc:pad + dc + self.map_size])

        # Frontier = dilated & not explored & not obstacle
        frontier = (dilated > 0.5) & (explored < 0.5) & (obstacle < 0.5)
        self.global_map[5] = frontier.astype(np.float32)

    def update(self, depth, semantic_categories, action=None):
        """Alias for update_vectorized (backward compatibility)."""
        return self.update_vectorized(depth, semantic_categories, action)
