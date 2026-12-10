
import gymnasium as gym
import ale_py

from gymnasium.wrappers import (
    AtariPreprocessing,
    FrameStackObservation
)


def create_environment(render_mode=None):

    # Register Atari games
    gym.register_envs(ale_py)

    # Create Breakout environment
    env = gym.make(
        "ALE/Breakout-v5",
        frameskip=1,
        render_mode=render_mode
    )

    # Preprocess Atari frames
    env = AtariPreprocessing(
        env,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False
    )

    # Stack 4 consecutive frames
    env = FrameStackObservation(
        env,
        stack_size=4
    )

    return env


if __name__ == "__main__":

    env = create_environment()

    observation, info = env.reset()

    print("Environment created successfully!")
    print("Observation shape:", observation.shape)
    print("Observation type:", observation.dtype)
    print("Number of actions:", env.action_space.n)

    print("Available actions:", env.unwrapped.get_action_meanings())

    env.close()
