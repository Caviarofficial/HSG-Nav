import torch
import torch.nn as nn
import numpy as np

from utils.distributions import Categorical
from utils.model import Flatten, NNBase


class HierarchicalGoalSelector(NNBase):
    """
    Attention-based goal selector that scores K candidate subgoals
    and selects one as the long-term navigation goal.
    Replaces the continuous coordinate regression in SemExp.
    """

    def __init__(self, input_shape, num_candidates=8, hidden_size=256,
                 num_sem_categories=16, candidate_feat_dim=5,
                 recurrent=False):
        super(HierarchicalGoalSelector, self).__init__(
            recurrent, hidden_size, hidden_size)

        self.K = num_candidates
        self.hidden_size = hidden_size
        self.candidate_feat_dim = candidate_feat_dim

        out_size = int(input_shape[1] / 16.) * int(input_shape[2] / 16.)

        self.map_encoder = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(num_sem_categories + 8, 32, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, stride=1, padding=1),
            nn.ReLU(),
            Flatten()
        )

        map_feat_dim = out_size * 32
        self.orientation_emb = nn.Embedding(72, 8)
        self.goal_emb = nn.Embedding(num_sem_categories, 8)

        context_dim = map_feat_dim + 8 + 8
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_size),
            nn.ReLU(),
        )

        self.candidate_proj = nn.Sequential(
            nn.Linear(candidate_feat_dim, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, hidden_size),
        )

        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)

        self.critic_linear = nn.Linear(hidden_size, 1)

        self.train()

    def forward(self, map_input, candidate_features, extras,
                rnn_hxs=None, masks=None):
        """
        Args:
            map_input: (B, C, H, W) global semantic map input
            candidate_features: (B, K, 5) candidate feature vectors
            extras: (B, 2) [orientation_id, goal_cat_id]
            rnn_hxs: recurrent hidden state (unused if not recurrent)
            masks: (B,) episode masks

        Returns:
            value: (B,) state value
            scores: (B, K) candidate scores (logits)
            rnn_hxs: updated hidden state
        """
        batch_size = map_input.shape[0]

        map_feat = self.map_encoder(map_input)
        orientation_emb = self.orientation_emb(extras[:, 0].long())
        goal_emb = self.goal_emb(extras[:, 1].long())

        context = torch.cat([map_feat, orientation_emb, goal_emb], dim=1)
        context = self.context_proj(context)  # (B, hidden_size)

        if self.is_recurrent and rnn_hxs is not None and masks is not None:
            context, rnn_hxs = self._forward_gru(context, rnn_hxs, masks)

        query = self.query_proj(context)  # (B, hidden_size)

        cand_emb = self.candidate_proj(candidate_features)  # (B, K, hidden_size)
        keys = self.key_proj(cand_emb)  # (B, K, hidden_size)

        scale = self.hidden_size ** 0.5
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2) / scale
        # (B, K)

        value = self.critic_linear(context).squeeze(-1)  # (B,)

        return value, scores, rnn_hxs


class HSGNavPolicy(nn.Module):
    """
    Full HSG-Nav policy wrapping the HierarchicalGoalSelector
    with action distribution and PPO interface.
    """

    def __init__(self, obs_shape, num_candidates=8, num_sem_categories=16,
                 hidden_size=256, candidate_feat_dim=5, recurrent=False):
        super(HSGNavPolicy, self).__init__()

        self.K = num_candidates
        self.network = HierarchicalGoalSelector(
            obs_shape, num_candidates=num_candidates,
            hidden_size=hidden_size,
            num_sem_categories=num_sem_categories,
            candidate_feat_dim=candidate_feat_dim,
            recurrent=recurrent)

        self.dist = Categorical(num_candidates, num_candidates)
        self.rec_state_size = self.network.rec_state_size

    def act(self, map_input, candidate_features, extras,
            rnn_hxs=None, masks=None, deterministic=False):
        """
        Select a candidate subgoal.

        Returns:
            value: state value
            action: selected candidate index (B,)
            action_log_prob: log probability of selected action
            rnn_hxs: updated recurrent state
        """
        value, scores, rnn_hxs = self.network(
            map_input, candidate_features, extras, rnn_hxs, masks)

        probs = torch.softmax(scores, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if deterministic:
            action = scores.argmax(dim=-1)
        else:
            action = dist.sample()

        action_log_prob = dist.log_prob(action)

        return value, action, action_log_prob, rnn_hxs

    def get_value(self, map_input, candidate_features, extras,
                  rnn_hxs=None, masks=None):
        value, _, _ = self.network(
            map_input, candidate_features, extras, rnn_hxs, masks)
        return value

    def evaluate_actions(self, map_input, candidate_features, extras,
                         action, rnn_hxs=None, masks=None):
        """Evaluate actions for PPO update."""
        value, scores, rnn_hxs = self.network(
            map_input, candidate_features, extras, rnn_hxs, masks)

        probs = torch.softmax(scores, dim=-1)
        dist = torch.distributions.Categorical(probs)

        action_log_prob = dist.log_prob(action.squeeze(-1))
        dist_entropy = dist.entropy()

        return value, action_log_prob, dist_entropy, rnn_hxs


class RewardDecomposer:
    """
    Decomposes the navigation reward into four components:
    R_total = alpha * R_sem + beta * R_exp + gamma * R_hist + delta * R_eff
    """

    def __init__(self, alpha=0.3, beta=0.2, gamma=0.2, delta=0.3,
                 history_threshold=5.0, map_resolution=5):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.history_threshold = history_threshold
        self.map_resolution = map_resolution

    def compute_reward(self, prev_map, curr_map, prev_pos, curr_pos,
                       goal_pos, goal_cat_id, sem_channels,
                       history_map, prev_goal_dist=None, curr_goal_dist=None):
        """
        Compute decomposed reward.

        Args:
            prev_map: previous explored map (H, W)
            curr_map: current explored map (H, W)
            prev_pos: previous agent position (row, col)
            curr_pos: current agent position (row, col)
            goal_pos: current long-term goal position (row, col)
            goal_cat_id: target category index
            sem_channels: (n_cat, H, W) semantic map channels
            history_map: (H, W) visit count map
            prev_goal_dist: previous distance to goal (optional)
            curr_goal_dist: current distance to goal (optional)

        Returns:
            total_reward: scalar
            reward_components: dict with individual components
        """
        r_exp = self._exploration_gain(prev_map, curr_map)
        r_sem = self._semantic_gain(prev_pos, curr_pos, goal_cat_id,
                                    sem_channels)
        r_hist = self._history_penalty(curr_pos, history_map)
        r_eff = self._path_efficiency(prev_goal_dist, curr_goal_dist)

        total = (self.alpha * r_sem + self.beta * r_exp +
                 self.gamma * r_hist + self.delta * r_eff)

        components = {
            'r_semantic': r_sem,
            'r_exploration': r_exp,
            'r_history': r_hist,
            'r_efficiency': r_eff,
            'r_total': total
        }
        return total, components

    def _exploration_gain(self, prev_map, curr_map):
        """Reward for newly explored area (same as SemExp)."""
        if isinstance(prev_map, torch.Tensor):
            prev_area = prev_map.sum().item()
            curr_area = curr_map.sum().item()
        else:
            prev_area = prev_map.sum()
            curr_area = curr_map.sum()

        gain = (curr_area - prev_area) * (self.map_resolution / 100.0) ** 2
        return gain

    def _semantic_gain(self, prev_pos, curr_pos, goal_cat_id, sem_channels):
        """Reward for moving closer to semantically relevant regions."""
        if isinstance(sem_channels, torch.Tensor):
            sem_channels = sem_channels.cpu().numpy()

        n_cat = sem_channels.shape[0]
        target_mask = np.zeros_like(sem_channels[0])

        for cat_id in range(n_cat):
            if cat_id == goal_cat_id:
                target_mask = np.maximum(target_mask,
                                         sem_channels[cat_id])

        if target_mask.sum() < 1:
            return 0.0

        target_points = np.argwhere(target_mask > 0.5)
        if len(target_points) == 0:
            return 0.0

        target_center = target_points.mean(axis=0)

        prev_dist = np.linalg.norm(np.array(prev_pos) - target_center)
        curr_dist = np.linalg.norm(np.array(curr_pos) - target_center)

        H = sem_channels.shape[1]
        max_dist = H * np.sqrt(2)
        gain = (prev_dist - curr_dist) / (max_dist + 1e-8)

        return float(gain)

    def _history_penalty(self, curr_pos, history_map):
        """Penalty for revisiting well-explored regions."""
        if history_map is None:
            return 0.0

        if isinstance(history_map, torch.Tensor):
            history_map = history_map.cpu().numpy()

        row, col = int(curr_pos[0]), int(curr_pos[1])
        H, W = history_map.shape
        row = np.clip(row, 0, H - 1)
        col = np.clip(col, 0, W - 1)

        r = 3
        r1, r2 = max(0, row - r), min(H, row + r + 1)
        c1, c2 = max(0, col - r), min(W, col + r + 1)
        patch = history_map[r1:r2, c1:c2]

        avg_visits = np.clip(patch.mean(), 0, self.history_threshold)
        penalty = -avg_visits / self.history_threshold

        return float(penalty)

    def _path_efficiency(self, prev_goal_dist, curr_goal_dist):
        """Reward for making progress toward the selected subgoal."""
        if prev_goal_dist is None or curr_goal_dist is None:
            return 0.0
        if prev_goal_dist < 1e-8:
            return 0.0

        progress = (prev_goal_dist - curr_goal_dist) / (prev_goal_dist + 1e-8)
        return float(np.clip(progress, -1.0, 1.0))
