import tensorflow as tf
from keras.layers import Dense, Input
from keras import Sequential
from keras.losses import MeanSquaredError
from keras.optimizers import Adam
from collections import deque
import random
from keras.models import load_model
import typing
import json


def _create_q_network(state_shape, number_of_actions):
    model = Sequential(
        [
            Input(shape=state_shape),
            Dense(512, activation="relu"),
            Dense(512, activation="relu"),
            Dense(number_of_actions, activation="linear"),
        ]
    )
    return model


loss_function = MeanSquaredError()


def create_dqn_networks(
    state_shape,
    number_of_actions,
    alpha: float,
):
    q_network = _create_q_network(state_shape, number_of_actions)
    target_q_network = _create_q_network(state_shape, number_of_actions)
    target_q_network.set_weights(q_network.get_weights())
    optimizer = Adam(learning_rate=alpha)

    return q_network, target_q_network, optimizer


@tf.function
def _train_step(
    q_main: Sequential,
    q_target: Sequential,
    states: tf.Tensor,
    actions: tf.Tensor,
    rewards: tf.Tensor,
    next_states: tf.Tensor,
    dones: tf.Tensor,
    gamma: float,
    n_actions: int,
    optimizer: Adam,
):
    n_actions = tf.cast(n_actions, tf.int32)

    next_q_main = q_main(next_states, training=False)
    best_actions = tf.argmax(next_q_main, axis=1)

    next_q_target = q_target(next_states, training=False)
    best_action_mask = tf.one_hot(best_actions, n_actions)

    target_values = tf.reduce_sum(next_q_target * best_action_mask, axis=1)
    targets = rewards + (gamma * target_values * (1.0 - dones))  # type: ignore

    with tf.GradientTape() as tape:
        current_q_main = q_main(states, training=True)

        actions_mask = tf.one_hot(actions, n_actions)
        predicts = tf.reduce_sum(current_q_main * actions_mask, axis=1)

        loss = loss_function(targets, predicts)

    grads = tape.gradient(loss, q_main.trainable_variables)
    optimizer.apply_gradients(zip(grads, q_main.trainable_variables))  # type: ignore
    return loss


def train(
    q_main: Sequential,
    q_target: Sequential,
    optimizer: Adam,
    memory: deque,
    batch_size: int,
    gamma: float,
):
    if len(memory) < batch_size:
        return

    mini_batch = random.sample(memory, batch_size)

    states, actions, rewards, next_states, dones = zip(*mini_batch)

    states = tf.convert_to_tensor(states, dtype=tf.float32)
    actions = tf.convert_to_tensor(actions, dtype=tf.int32)
    rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
    next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
    dones = tf.convert_to_tensor(dones, dtype=tf.float32)

    n_actions = q_main.output_shape[1]

    loss = _train_step(
        q_main,
        q_target,
        states,
        actions,
        rewards,
        next_states,
        dones,
        gamma,
        n_actions,
        optimizer,
    )
    return loss


def update_target_network(q_main: Sequential, q_target: Sequential, tua=0.005):
    for main_var, target_var in zip(
        q_main.trainable_variables, q_target.trainable_variables
    ):
        new_val = tua * main_var + (1 - tua) * target_var
        target_var.assign(new_val)


def load(model_name: str):
    q_main = typing.cast(
        Sequential,
        load_model(f"./models/{model_name}_main.keras"),
    )
    q_target = typing.cast(
        Sequential,
        load_model(f"./models/{model_name}_target.keras"),
    )

    with open(f"./models/{model_name}_hyperparameters.json", "r") as f:
        hyperparameters = dict(json.load(f))

    optimizer = Adam(learning_rate=hyperparameters["alpha"])

    return q_main, q_target, optimizer, hyperparameters


def save(
    q_main: Sequential, q_target: Sequential, hyperparameters: dict, model_name: str
):
    q_main.save(f"./models/{model_name}_main.keras")
    q_target.save(f"./models/{model_name}_target.keras")
    with open(f"./models/{model_name}_hyperparameters.json", "w") as f:
        json.dump(hyperparameters, f)
