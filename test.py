from collections import deque
import gymnasium as gym
from gymnasium.spaces import Discrete
import agent
import model
import typing

env = gym.make(
    "LunarLander-v3",
    render_mode="human",
    enable_wind=False,
)

state_shape = env.observation_space.shape
n_actions = typing.cast(int, typing.cast(Discrete, env.action_space).n)

print("State shape:", state_shape)
print("Number of actions:", n_actions)


q_main, q_target, optimizer, hyperparameters = model.load("256_d4_network_A.1.1500")


episodes = 10

epsilon = 0
# max_velocity = 2**0.5  # (1**2 + 1**2) ** (1/2)

max_frames = 1000

for episode in range(episodes):
    state, info = env.reset()

    done = False
    total_reward = 0

    for _ in range(max_frames):
        action = agent.choose_action(env, state, q_main, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        total_reward += float(reward)
        state = next_state

        if done:
            break

    print(f"Episode: {episode}, Score: {total_reward}, Epsilon: {epsilon:.2f}")


env.close()
