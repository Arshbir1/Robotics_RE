from real_env import RealMapEnv
from agent import QAgent
import numpy as np
import matplotlib.pyplot as plt

def train():
    env = RealMapEnv("orora_map.pgm")
    agent = QAgent()

    rewards = []

    for ep in range(3000):
        state = env.reset()
        total_reward = 0

        done = False
        steps = 0

        while not done and steps < 500:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)

            agent.update(state, action, reward, next_state)

            state = next_state
            total_reward += reward
            steps += 1

        agent.epsilon = max(0.01, agent.epsilon * 0.995)
        rewards.append(total_reward)

        if ep % 100 == 0:
            print(f"Episode {ep}, Reward: {total_reward}")

    agent.save()
    plot_rewards(rewards)


def plot_rewards(rewards):
    plt.plot(rewards)
    plt.title("Learning Curve")
    plt.show()


if __name__ == "__main__":
    train()
