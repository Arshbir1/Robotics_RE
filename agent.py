import numpy as np
import random
import pickle

class QAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0, load=False):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        if load:
            with open("q_table.pkl", "rb") as f:
                self.Q = pickle.load(f)
        else:
            self.Q = {}

    def get_Q(self, state):
        if state not in self.Q:
            self.Q[state] = [0, 0, 0, 0]
        return self.Q[state]

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        return int(np.argmax(self.get_Q(state)))

    def choose_action_greedy(self, state):
        return int(np.argmax(self.get_Q(state)))

    def update(self, state, action, reward, next_state):
        q_values = self.get_Q(state)
        next_q = self.get_Q(next_state)

        q_values[action] += self.alpha * (
            reward + self.gamma * max(next_q) - q_values[action]
        )

    def save(self):
        with open("q_table.pkl", "wb") as f:
            pickle.dump(self.Q, f)
