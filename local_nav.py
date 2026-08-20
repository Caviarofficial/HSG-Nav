"""
Deterministic local navigation policy for ObjectNav.
Uses habitat-sim's navmesh pathfinder for shortest-path waypoint following.
"""
import numpy as np


class LocalNavigationPolicy:
    """
    Pathfinder-based local policy:
    1. Convert map goal to world coordinates
    2. Use pathfinder to get waypoints
    3. Follow waypoints with turn-then-forward control
    """

    def __init__(self, sim, mapper, turn_threshold=0.3):
        """
        Args:
            sim: habitat_sim.Simulator instance (for pathfinder)
            mapper: SemanticMapper instance (for coordinate conversion)
            turn_threshold: radians, below this angle just go forward
        """
        self.sim = sim
        self.mapper = mapper
        self.turn_threshold = turn_threshold
        self.current_waypoint = None
        self.stuck_count = 0
        self.prev_pos = None
        self.turn_dir = None        # committed turn direction (2=left, 3=right)
        self.escape_steps = 0       # remaining forced-forward escape steps

    def reset(self):
        self.current_waypoint = None
        self.stuck_count = 0
        self.prev_pos = None
        self.turn_dir = None
        self.escape_steps = 0

    def set_goal(self, goal_map_pos):
        """Set a new navigation goal in map coordinates."""
        # Convert map pos to world coordinates
        r, c = goal_map_pos
        x_cm = c * self.mapper.map_resolution
        z_cm = r * self.mapper.map_resolution
        world_x = (x_cm - self.mapper.map_size_cm / 2.0) / 100.0
        world_z = (z_cm - self.mapper.map_size_cm / 2.0) / 100.0

        agent_pos = self.sim.get_agent(0).get_state().position
        target = np.array([world_x, agent_pos[1], world_z])

        # Snap target to navmesh
        snapped = self.sim.pathfinder.snap_point(target)
        if np.isnan(snapped).any():
            snapped = target

        self.target_world = snapped
        self._update_waypoint()

    def _update_waypoint(self):
        """Find next waypoint along shortest path to target."""
        import habitat_sim
        agent_pos = self.sim.get_agent(0).get_state().position

        path = habitat_sim.ShortestPath()
        path.requested_start = agent_pos
        path.requested_end = self.target_world
        found = self.sim.pathfinder.find_path(path)

        if found and len(path.points) > 1:
            # Use second waypoint (first is current position)
            self.current_waypoint = np.array(path.points[1])
        else:
            # Direct line to target
            self.current_waypoint = self.target_world

    def get_action(self):
        """
        Compute next action to navigate toward current waypoint.
        Returns: 1=forward, 2=turn_left, 3=turn_right
        """
        if self.current_waypoint is None:
            return 1

        agent_state = self.sim.get_agent(0).get_state()
        agent_pos = agent_state.position

        # Stuck detection
        pos_tuple = (round(agent_pos[0], 2), round(agent_pos[2], 2))
        if self.prev_pos == pos_tuple:
            self.stuck_count += 1
        else:
            self.stuck_count = 0
        self.prev_pos = pos_tuple

        # Forced-forward escape: if we recently detected a stall, push forward a
        # few steps to physically leave the stuck cell instead of only turning
        # (turning alone re-enters the same limit cycle).
        if self.escape_steps > 0:
            self.escape_steps -= 1
            return 1

        if self.stuck_count > 5:
            self.stuck_count = 0
            self.turn_dir = None
            self._update_waypoint()
            self.escape_steps = 3   # commit to forward motion to break the stall
            return 1

        # Check if reached waypoint
        dist_to_wp = np.linalg.norm(agent_pos - self.current_waypoint)
        if dist_to_wp < 0.3:
            self._update_waypoint()

        # Compute angle to waypoint
        dx = self.current_waypoint[0] - agent_pos[0]
        dz = self.current_waypoint[2] - agent_pos[2]
        target_angle = np.arctan2(dx, dz)

        # Get current heading
        rot = agent_state.rotation
        fwd_local = np.quaternion(0, 0, 0, -1)
        fwd_world = rot * fwd_local * np.conjugate(rot)
        current_angle = np.arctan2(fwd_world.x, fwd_world.z)

        angle_diff = target_angle - current_angle
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi

        if abs(angle_diff) <= self.turn_threshold:
            # Aligned: clear any committed turn and go forward.
            self.turn_dir = None
            return 1

        # Misaligned: commit to a single turn direction until aligned. Without
        # this commitment, a target near the antipode (~180 deg) makes the sign
        # of angle_diff flip every 30-deg step, trapping the agent in a turn-only
        # limit cycle (it never reaches the forward branch). Once a direction is
        # chosen, keep turning that way until the error falls within threshold.
        if self.turn_dir is None:
            self.turn_dir = 2 if angle_diff > 0 else 3
        return self.turn_dir
