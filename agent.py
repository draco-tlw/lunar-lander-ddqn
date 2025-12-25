import gymnasium as gym
import numpy as np
from keras.models import Sequential
import tensorflow as tf

# actions:
# 0: do nothing
# 1: fire left orientation engine
# 2: fire main engine
# 3: fire right orientation engine


def choose_action(
    env: gym.Env,
    state: np.ndarray,
    model: Sequential,
    epsilon: float,
) -> int:
    if np.random.rand() < epsilon:
        return env.action_space.sample()

    state_tensor = np.expand_dims(state, axis=0)
    q_values = model(state_tensor, training=False)
    return int(tf.argmax(q_values[0]).numpy())
