from collections import deque
import gymnasium as gym
from gymnasium.spaces import Discrete
import agent
import model
import typing

env = gym.make("LunarLander-v3")

state_shape = env.observation_space.shape
n_actions = typing.cast(int, typing.cast(Discrete, env.action_space).n)

print("State shape:", state_shape)
print("Number of actions:", n_actions)


hyperparameters = {
    "alpha": 10**-4,  # learning rate
    "gamma": 0.999,  # discount factor
    "tau": 0.005,  # target network update rate
    "batch_size": 512,
    "memory_size": 256_000,
    "min_epsilon": 0.01,
    # "reward_death": -100,
    # "reward_landing": 100,
    # "reward_fuel": -0.5,
    # "reward_leg_ground_touch": 10,
    # "reward_proximity_to_landing_pad": 0.1,
}

q_main, q_target, optimizer = model.create_dqn_networks(
    state_shape, n_actions, hyperparameters["alpha"]
)

memory = deque(maxlen=hyperparameters["memory_size"])

episodes = 500

epsilon = 1
epsilon_decay = hyperparameters["min_epsilon"] ** (1 / episodes)
# max_velocity = 2**0.5  # (1**2 + 1**2) ** (1/2)

rewards_queue = deque(maxlen=50)

max_frames = 1000

for episode in range(episodes):
    state, info = env.reset()

    total_reward = 0

    for _ in range(max_frames):
        action = agent.choose_action(env, state, q_main, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # reward = 0
        # if terminated:
        #     if env_reward == 100:
        #         reward += hyperparameters["reward_landing"]
        #         print("Landed!")
        #     else:
        #         reward += hyperparameters["reward_death"]
        # else:
        #     last_distance = (state[0] ** 2 + state[1] ** 2) ** 0.5
        #     current_distance = (next_state[0] ** 2 + next_state[1] ** 2) ** 0.5

        #     if current_distance < last_distance:
        #         reward += hyperparameters["reward_proximity_to_landing_pad"]
        #     else:
        #         reward -= hyperparameters["reward_proximity_to_landing_pad"]

        #     if action == 2:
        #         reward += hyperparameters["reward_fuel"]
        #     elif action == 1 or action == 3:
        #         reward += hyperparameters["reward_fuel"] / 10

        #     x_velocity = next_state[2]
        #     y_velocity = next_state[3]
        #     velocity = (x_velocity**2 + y_velocity**2) ** 0.5
        #     velocity_bonus = max(0.0, (max_velocity - velocity) / max_velocity)

        #     if next_state[6] == 1.0:  # left leg
        #         reward += velocity_bonus * hyperparameters["reward_leg_ground_touch"]
        #     if next_state[7] == 1.0:  # right leg
        #         reward += velocity_bonus * hyperparameters["reward_leg_ground_touch"]

        memory.append((state, action, reward, next_state, done))

        total_reward += float(reward)
        state = next_state.copy()

        model.train(
            q_main,
            q_target,
            optimizer,
            memory,
            hyperparameters["batch_size"],
            hyperparameters["gamma"],
        )
        model.update_target_network(q_main, q_target, hyperparameters["tau"])

        if done:
            break

    print(f"Episode: {episode}, Score: {total_reward}, Epsilon: {epsilon:.2f}")
    rewards_queue.append(total_reward)

    if epsilon > hyperparameters["min_epsilon"]:
        epsilon *= epsilon_decay
        # epsilon = max(min_epsilon, epsilon)

model.save(q_main, q_target, hyperparameters, "512_d2_network_A")
print("average reward last 50 episodes:", sum(rewards_queue) / len(rewards_queue))

env.close()
