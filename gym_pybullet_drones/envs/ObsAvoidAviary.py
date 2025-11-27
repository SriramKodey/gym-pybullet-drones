import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

class ObstacleAvoidAviary(BaseRLAviary):
    """Single agent Obstacle Avoidance RL problem."""

    ################################################################################
    
    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 target_pos=None,

                 obstacles=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.RPM,
                 ):
        """Initialization of a single agent RL environment.

        Using the generic single agent RL superclass.

        Parameters
        ----------
        drone_model : DroneModel, optional
            The desired drone type (detailed in an .urdf file in folder `assets`).
        initial_xyzs: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial XYZ position of the drones.
        initial_rpys: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial orientations of the drones (in radians).
        obstacles: ndarray | None, optional
            (NUM_OBSTACLES, 3)-shaped array containing the XYZ position of the obstacles.
        physics : Physics, optional
            The desired implementation of PyBullet physics/custom dynamics.
        pyb_freq : int, optional
            The frequency at which PyBullet steps (a multiple of ctrl_freq).
        ctrl_freq : int, optional
            The frequency at which the environment steps.
        gui : bool, optional
            Whether to use PyBullet's GUI.
        record : bool, optional
            Whether to save a video of the simulation.
        obs : ObservationType, optional
            The type of observation space (kinematic information or vision)
        act : ActionType, optional
            The type of action space (1 or 3D; RPMS, thurst and torques, or waypoint with PID control)

        """
        self.TARGET_POS = np.array([0,0,2]) # Changed target position for obstacle avoidance
        self.EPISODE_LEN_SEC = 10

        self.custom_obstacles = obstacles
        super().__init__(drone_model=drone_model,
                 num_drones=1,
                 initial_xyzs=initial_xyzs,
                 initial_rpys=initial_rpys,
                 physics=physics,
                 pyb_freq=pyb_freq,
                 ctrl_freq=ctrl_freq,
                 gui=gui,
                 record=record,
                 obs=obs,
                 act=act,
                 )
        
    ################################################################################

    def _computeReward(self): ## think about if you want to penalize the reward for being too close to obstacles or truncate
        """Computes the reward at the current step.

        The reward is computed as the negative Euclidean distance from the target position,
        penalized by a large value if a collision with an obstacle occurs.

        Returns
        -------
        float
            The computed reward.

        """
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        distance_to_target = np.linalg.norm(pos - self.TARGET_POS)

        reward = 50.0 # base reward

        if pos[2] < 0.1 or pos[2] > 2.1:  # Penalize if drone is too low or too high
            reward = -50.0

        elif abs(pos[2]) < 0.2: # Penalize if drone is out of bounds
            reward = -10.0

        # Base reward is negative distance to target
        reward -= 25*(distance_to_target)

        # Check for collisions with obstacles
        collision = False
        for obs_id in self.obstacle_ids:
            contacts = p.getContactPoints(bodyA=self.DRONE_IDS[0], bodyB=obs_id)
            if len(contacts) > 0:
                collision = True
                break

        if collision:
            reward -= 50  # Large penalty for collision

        return reward

    ################################################################################

    def _addObstacles(self):
        """
        Add vertical pole obstacles to the environment.

        Each entry in self.custom_obstacles is treated as the center position of a pole: [x, y, z].
        For a given position, a static vertical pole is created with:

        Height = 2 * z (the pole spans from ground z=0 to z=2z and is centered at z)
        Square cross-section of 0.1 x 0.1 meters
        Red color (RGBA = [1, 0, 0, 1])
        Mass = 0 (static)
        The pole is implemented as a PyBullet box primitive and placed at pos using createMultiBody.
        All created body IDs are appended to self.obstacle_ids.

        If self.custom_obstacles is None, the method defers to the parent implementation via super()._addObstacles().
        Unsupported entries are ignored with a warning.

        Returns:
        None
        """
        self.obstacle_ids = []

        if getattr(self, 'custom_obstacles', None) is None:
            # let the base class add its default obstacles (landmarks for RGB)
            super()._addObstacles()
            return

        for obs in self.custom_obstacles:
            # position-like entry
            if isinstance(obs, (list, tuple, np.ndarray)) and len(obs) >= 3:
                pos = [float(obs[0]), float(obs[1]), float(obs[2])]
                h = 2*pos[2]
                col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, h], physicsClientId=self.CLIENT)
                vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, h], rgbaColor=[1, 0, 0, 1], physicsClientId=self.CLIENT)
                oid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=pos, physicsClientId=self.CLIENT)
                self.obstacle_ids.append(oid)

            else:
                print(f"[WARNING] Unsupported obstacle entry: {obs}")

        return
    
    ################################################################################

    def _computeTerminated(self):
        """Computes the current done value.

        Returns
        -------
        bool
            The done signal.

        """
        state = self._getDroneStateVector(0)
        pos = state[0:3]

        if pos[2] <= 0.1:  # Terminate if drone is too low after take-off
            return True
            
        if pos[2] > 2.1:  # Terminate if drone is too high
            return True

        # Terminate if drone is within 0.2m of target position
        if np.linalg.norm(pos - self.TARGET_POS) < 0.2:
            return True

        # Terminate if collision with any obstacle
        for obs_id in self.obstacle_ids:
            contacts = p.getContactPoints(bodyA=self.DRONE_IDS[0], bodyB=obs_id)
            if len(contacts) > 0:
                return True

        return False
    
    ################################################################################

    def _computeTruncated(self):
        """Computes the current truncated value.

        Returns
        -------
        bool
            Whether the current episode timed out.

        """
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        if (abs(state[0] - self.TARGET_POS[0]) > 1.5 or abs(state[1] - self.TARGET_POS[1]) > 1.5 or state[2] > 2.0 # Truncate when the drone is too far away
             or abs(state[7]) > .4 or abs(state[8]) > .4 # Truncate when the drone is too tilted
        ):
            return True

        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False
        

    ###############################3

    def _computeObs(self):
        return self._getDroneStateVector(0)
        
    ################################################################################

    def _computeInfo(self):
        return {}
        
    ################################################################################

    def set_custom_obstacles(self, obstacles):
        """
        Set  custom obstacles at runtime.

        Parameters
        - obstacles: list-like or None. See `_addObstacles` for supported formats.
        """
        self.custom_obstacles = obstacles
        # add new obstacles immediately
        self._addObstacles()

    def set_target_point(self, target_point):
        """
        Sets the desired target point
        """
        self.TARGET_POS = [target_point[0], target_point[1], target_point[2]]

    def set_eps_length(self, eps_length):
        self.EPISODE_LEN_SEC = float(eps_length)