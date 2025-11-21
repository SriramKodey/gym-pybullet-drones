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
        obstacles : bool, optional
            Whether to include obstacles in the environment.

        """
        self.TARGET_POS = np.array([4,5,1]) # Changed target position for obstacle avoidance
        self.EPISODE_LEN_SEC = 10
        # store custom obstacles before calling super so overridden
        # _addObstacles will see them if the parent calls it during init
        self.custom_obstacles = obstacles
        super().__init__(drone_model=drone_model,
                 num_drones=1,
                 initial_xyzs=initial_xyzs,
                 initial_rpys=initial_rpys,
                 obstacles=obstacles,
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

        # Base reward is negative distance to target
        reward = -distance_to_target

        # Check for collisions with obstacles
        collision = False
        for obs_id in self.obstacle_ids:
            contacts = self._pyb_client.getContactPoints(bodyA=self.drone_ids[0], bodyB=obs_id)
            if len(contacts) > 0:
                collision = True
                break

        if collision:
            reward -= 100  # Large penalty for collision

        return reward

    ################################################################################

    def _addObstacles(self):
        """Add custom obstacles to the environment.

        If `self.custom_obstacles` is None, fall back to the parent implementation.
        Supported formats for entries in `self.custom_obstacles`:
        - iterable/array-like of length >= 3: treated as [x,y,z] position and
          attempts to load `cube_small.urdf` at that position (fallback to a box primitive).
        - dict with `'type'` key:
            {'type':'urdf', 'path':'duck_vhacd.urdf', 'pos':[x,y,z], 'orn':[r,p,y]}
            {'type':'box',  'halfExtents':[hx,hy,hz], 'pos':[x,y,z], 'orn':[r,p,y], 'rgba':[r,g,b,a], 'mass':0}
        The created pybullet body ids are stored in `self.obstacle_ids`.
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
                try:
                    oid = p.loadURDF("cube_small.urdf",
                                     pos,
                                     p.getQuaternionFromEuler([0, 0, 0]),
                                     physicsClientId=self.CLIENT)
                except Exception:
                    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1], physicsClientId=self.CLIENT)
                    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1], rgbaColor=[1, 0, 0, 1], physicsClientId=self.CLIENT)
                    oid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=pos, physicsClientId=self.CLIENT)
                self.obstacle_ids.append(oid)

            # dict-driven specifications
            elif isinstance(obs, dict):
                t = obs.get('type', '').lower()
                if t == 'urdf':
                    path = obs.get('path', 'cube_small.urdf')
                    pos = obs.get('pos', [0, 0, 0])
                    orn = obs.get('orn', [0, 0, 0])
                    quat = p.getQuaternionFromEuler(orn)
                    oid = p.loadURDF(path, pos, quat, physicsClientId=self.CLIENT)
                    self.obstacle_ids.append(oid)

                elif t == 'box':
                    he = obs.get('halfExtents', [0.1, 0.1, 0.1])
                    rgba = obs.get('rgba', [1, 0, 0, 1])
                    mass = obs.get('mass', 0)
                    pos = obs.get('pos', [0, 0, 0])
                    orn = obs.get('orn', [0, 0, 0])
                    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he, physicsClientId=self.CLIENT)
                    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=rgba, physicsClientId=self.CLIENT)
                    quat = p.getQuaternionFromEuler(orn)
                    oid = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=pos, baseOrientation=quat, physicsClientId=self.CLIENT)
                    self.obstacle_ids.append(oid)

                else:
                    print(f"[WARNING] Unknown obstacle spec: {obs}")
                    continue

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

        # Terminate if drone is within 0.2m of target position
        if np.linalg.norm(pos - self.TARGET_POS) < 0.2:
            return True

        # Terminate if collision with any obstacle
        for obs_id in self.obstacle_ids:
            contacts = self._pyb_client.getContactPoints(bodyA=self.drone_ids[0], bodyB=obs_id)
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
        if (abs(state[0]) > 1.5 or abs(state[1]) > 1.5 or state[2] > 2.0 # Truncate when the drone is too far away
             or abs(state[7]) > .4 or abs(state[8]) > .4 # Truncate when the drone is too tilted
        ):
            return True
        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False
        
    ################################################################################

    def set_custom_obstacles(self, obstacles, clear_existing: bool = True):
        """Set or replace the custom obstacles at runtime.

        Parameters
        - obstacles: list-like or None. See `_addObstacles` for supported formats.
        - clear_existing: if True, remove any previously created obstacle bodies.
        """
        # remove existing obstacle bodies if requested
        if clear_existing and hasattr(self, 'obstacle_ids'):
            for oid in list(self.obstacle_ids):
                try:
                    p.removeBody(oid, physicsClientId=self.CLIENT)
                except Exception:
                    pass
            self.obstacle_ids = []

        self.custom_obstacles = obstacles
        # add new obstacles immediately
        self._addObstacles()