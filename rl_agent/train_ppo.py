# rl_agent/train_ppo.py
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from rl_agent.env import CampusEnergyEnv
import os

def train():
    print("Initializing Environment...")
    env = CampusEnergyEnv(max_steps=168)  # 1 week of hourly steps

    print("Validating Environment...")
    check_env(env, warn=True)

    print("Setting up PPO Agent...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        tensorboard_log="./logs/ppo_energy/"
    )

    print("Starting Training...")
    # 100,000 steps is good for a quick test. Increase to 200k-300k for better results.
    model.learn(total_timesteps=300_000)

    # Save the model inside the models/ folder you already have
    os.makedirs("models", exist_ok=True)
    model.save("models/ppo_energy_agent")
    print("Success! Model saved to models/ppo_energy_agent.zip")

if __name__ == "__main__":
    train()