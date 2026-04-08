import numpy as np
import cv2

class RealMapEnv:
    def __init__(self, map_path):
        img = cv2.imread(map_path, 0)

        # Convert image → grid
        self.grid = np.zeros_like(img)
        self.grid[img < 200] = 1  # obstacles

        self.rows, self.cols = self.grid.shape

        self.start = (10, 10)
        self.goal = (self.rows - 20, self.cols - 20)

        self.actions = [(0,1),(1,0),(0,-1),(-1,0)]

    def reset(self):
        self.agent_pos = self.start
        return self.agent_pos

    def step(self, action):
        dx, dy = self.actions[action]
        x, y = self.agent_pos
        nx, ny = x + dx, y + dy

        # Out of bounds
        if not (0 <= nx < self.rows and 0 <= ny < self.cols):
            return self.agent_pos, -5, False

        # Obstacle
        if self.grid[nx][ny] == 1:
            return self.agent_pos, -10, False

        old_dist = abs(x - self.goal[0]) + abs(y - self.goal[1])
        new_dist = abs(nx - self.goal[0]) + abs(ny - self.goal[1])

        self.agent_pos = (nx, ny)

        # Goal
        if self.agent_pos == self.goal:
            return self.agent_pos, 100, True

        # Reward shaping
        if new_dist < old_dist:
            return self.agent_pos, +1, False
        else:
            return self.agent_pos, -1, False
