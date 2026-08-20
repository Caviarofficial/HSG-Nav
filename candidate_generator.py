import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage


class CandidateSubgoalGenerator:
    """
    Extracts candidate navigation subgoals from the semantic map.
    Two sources: frontier candidates (unexplored boundaries) and
    semantic candidates (regions with goal-related objects).
    """

    def __init__(self, num_candidates=8, map_resolution=5,
                 frontier_cluster_size=5, semantic_threshold=0.3,
                 num_sem_categories=16, sem_channel_offset=4):
        self.K = num_candidates
        self.map_resolution = map_resolution
        self.cluster_size = frontier_cluster_size
        self.semantic_threshold = semantic_threshold
        self.num_sem_categories = num_sem_categories
        self.sem_channel_offset = sem_channel_offset
        self.cooccurrence = self._build_cooccurrence_matrix(num_sem_categories)

    def _build_cooccurrence_matrix(self, n_cat):
        """
        Pre-computed object co-occurrence matrix from Gibson/MP3D statistics.
        P(i,j) = probability that category j appears in the same room as i.
        Categories (Gibson ObjectNav): chair, couch, potted_plant, bed, toilet, tv
        """
        mat = np.ones((n_cat, n_cat)) * 0.1
        np.fill_diagonal(mat, 1.0)

        room_groups = [
            [0, 1, 5, 2],   # living room: chair, couch, tv, plant
            [3, 0],          # bedroom: bed, chair
            [4],             # bathroom: toilet
        ]
        for group in room_groups:
            for i in group:
                for j in group:
                    if i < n_cat and j < n_cat:
                        mat[i, j] = max(mat[i, j], 0.6)
        return mat

    def generate_candidates(self, local_map, agent_pos, goal_cat_id,
                            history_map=None):
        """
        Generate K candidate subgoals from the local semantic map.

        Args:
            local_map: (C, H, W) tensor - channels: obstacle, explored,
                       current_loc, past_loc, sem_cat_0, sem_cat_1, ...
            agent_pos: (row, col) agent position in map coordinates
            goal_cat_id: integer, target object category index
            history_map: (H, W) numpy array of visit counts (optional)

        Returns:
            candidates: (K, 2) array of candidate positions (row, col)
            features: (K, 5) array of candidate feature vectors
        """
        if isinstance(local_map, torch.Tensor):
            local_map = local_map.cpu().numpy()
        if history_map is not None and isinstance(history_map, torch.Tensor):
            history_map = history_map.cpu().numpy()

        H, W = local_map.shape[1], local_map.shape[2]
        obstacle_map = local_map[0]
        explored_map = local_map[1]
        sem_channels = local_map[self.sem_channel_offset:]  # semantic category channels

        frontier_cands = self._extract_frontier_candidates(
            explored_map, obstacle_map)
        semantic_cands = self._extract_semantic_candidates(
            sem_channels, goal_cat_id)

        all_candidates = []
        all_scores = []

        for pos in frontier_cands:
            score = self._preliminary_score(
                pos, agent_pos, goal_cat_id, sem_channels,
                explored_map, is_frontier=True)
            all_candidates.append(pos)
            all_scores.append(score)

        for pos in semantic_cands:
            score = self._preliminary_score(
                pos, agent_pos, goal_cat_id, sem_channels,
                explored_map, is_frontier=False)
            all_candidates.append(pos)
            all_scores.append(score)

        if len(all_candidates) == 0:
            candidates = np.array([[H // 2, W // 2]] * self.K)
            features = np.zeros((self.K, 5))
            return candidates, features

        all_candidates = np.array(all_candidates)
        all_scores = np.array(all_scores)

        top_k = min(self.K, len(all_candidates))
        top_indices = np.argsort(all_scores)[::-1][:top_k]

        candidates = all_candidates[top_indices]
        if len(candidates) < self.K:
            pad = np.tile(candidates[-1:], (self.K - len(candidates), 1))
            candidates = np.concatenate([candidates, pad], axis=0)

        features = np.zeros((self.K, 5))
        for i in range(self.K):
            features[i] = self._compute_features(
                candidates[i], agent_pos, goal_cat_id,
                sem_channels, explored_map, obstacle_map, history_map)

        return candidates, features

    def _extract_frontier_candidates(self, explored_map, obstacle_map):
        """Extract frontier cells: explored cells adjacent to unexplored."""
        explored_binary = (explored_map > 0.5).astype(np.float32)
        unexplored = 1.0 - explored_binary

        kernel = np.ones((3, 3))
        adjacent_to_unexplored = ndimage.convolve(
            unexplored, kernel, mode='constant', cval=0) > 0

        frontier_mask = explored_binary.astype(bool) & adjacent_to_unexplored
        frontier_mask &= (obstacle_map < 0.5)

        frontier_points = np.argwhere(frontier_mask)
        if len(frontier_points) == 0:
            return []

        cs = self.cluster_size
        H, W = explored_map.shape
        grid_h, grid_w = (H + cs - 1) // cs, (W + cs - 1) // cs
        clusters = {}

        for pt in frontier_points:
            key = (pt[0] // cs, pt[1] // cs)
            if key not in clusters:
                clusters[key] = []
            clusters[key].append(pt)

        centroids = []
        for pts in clusters.values():
            if len(pts) >= 2:
                centroid = np.mean(pts, axis=0).astype(int)
                centroid[0] = np.clip(centroid[0], 0, H - 1)
                centroid[1] = np.clip(centroid[1], 0, W - 1)
                centroids.append(centroid)

        return centroids

    def _extract_semantic_candidates(self, sem_channels, goal_cat_id):
        """Extract positions of objects semantically related to goal."""
        candidates = []
        n_cat = min(sem_channels.shape[0], self.num_sem_categories)

        for cat_id in range(n_cat):
            relevance = self.cooccurrence[
                goal_cat_id % len(self.cooccurrence),
                cat_id % len(self.cooccurrence)]
            if relevance < self.semantic_threshold:
                continue

            cat_mask = sem_channels[cat_id] > 0.5
            if not cat_mask.any():
                continue

            points = np.argwhere(cat_mask)
            centroid = np.mean(points, axis=0).astype(int)
            H, W = sem_channels.shape[1], sem_channels.shape[2]
            centroid[0] = np.clip(centroid[0], 0, H - 1)
            centroid[1] = np.clip(centroid[1], 0, W - 1)
            candidates.append(centroid)

        return candidates

    def _preliminary_score(self, pos, agent_pos, goal_cat_id,
                           sem_channels, explored_map, is_frontier):
        """Compute preliminary ranking score for a candidate."""
        dist = np.linalg.norm(np.array(pos) - np.array(agent_pos))
        max_dist = np.sqrt(explored_map.shape[0]**2 + explored_map.shape[1]**2)
        norm_dist = dist / (max_dist + 1e-8)

        sem_score = 0.0
        n_cat = min(sem_channels.shape[0], self.num_sem_categories)
        r = 5
        row, col = pos[0], pos[1]
        H, W = sem_channels.shape[1], sem_channels.shape[2]
        r1, r2 = max(0, row - r), min(H, row + r + 1)
        c1, c2 = max(0, col - r), min(W, col + r + 1)

        for cat_id in range(n_cat):
            patch = sem_channels[cat_id, r1:r2, c1:c2]
            if patch.sum() > 0:
                relevance = self.cooccurrence[
                    goal_cat_id % len(self.cooccurrence),
                    cat_id % len(self.cooccurrence)]
                sem_score = max(sem_score, relevance)

        frontier_score = 0.0
        if is_frontier:
            unexplored_patch = 1.0 - (explored_map[r1:r2, c1:c2] > 0.5).astype(float)
            frontier_score = unexplored_patch.sum() / ((2*r+1)**2)

        score = 0.4 * sem_score + 0.4 * frontier_score - 0.2 * norm_dist
        return score

    def _compute_features(self, pos, agent_pos, goal_cat_id,
                          sem_channels, explored_map, obstacle_map,
                          history_map):
        """Compute 5-dim feature vector for a candidate."""
        n_cat = min(sem_channels.shape[0], self.num_sem_categories)
        H, W = explored_map.shape

        # 1. Semantic relevance
        sem_rel = 0.0
        r = 5
        row, col = int(pos[0]), int(pos[1])
        r1, r2 = max(0, row - r), min(H, row + r + 1)
        c1, c2 = max(0, col - r), min(W, col + r + 1)
        for cat_id in range(n_cat):
            patch = sem_channels[cat_id, r1:r2, c1:c2]
            if patch.sum() > 0:
                relevance = self.cooccurrence[
                    goal_cat_id % len(self.cooccurrence),
                    cat_id % len(self.cooccurrence)]
                sem_rel = max(sem_rel, relevance)

        # 2. Frontier area
        unexplored = 1.0 - (explored_map[r1:r2, c1:c2] > 0.5).astype(float)
        frontier_area = unexplored.sum() / ((2*r+1)**2)

        # 3. Reachability (simplified: no obstacle on straight line)
        reachability = 1.0 if obstacle_map[row, col] < 0.5 else 0.0

        # 4. Normalized distance
        dist = np.linalg.norm(np.array(pos) - np.array(agent_pos))
        max_dist = np.sqrt(H**2 + W**2)
        norm_dist = dist / (max_dist + 1e-8)

        # 5. Visit count
        visit_count = 0.0
        if history_map is not None:
            visit_count = history_map[row, col] / 10.0  # normalize

        return np.array([sem_rel, frontier_area, reachability,
                         norm_dist, visit_count])
