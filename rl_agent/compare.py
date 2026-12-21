# rl_agent/compare.py
from stable_baselines3 import PPO
from rl_agent.env import CampusEnergyEnv
import numpy as np
import matplotlib.pyplot as plt
import os

def run_rule_based(env, episodes=5):
    """Dumb schedule: force 22°C when occupied, wasting energy at peak times."""
    total_energy = 0.0
    total_reward = 0.0

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            occupancy = obs[2]
            
            # DUMB RULE: Always target 22°C if occupied
            target = 22.0 if occupancy > 0 else 26.0
            current_setpoint = 24.0  
            
            # Calculate action needed to reach target
            action = [(target - current_setpoint)]
            action = [max(-1.0, min(1.0, action[0]))]

            obs, reward, terminated, truncated, info = env.step(action)
            total_energy += info["energy"]
            total_reward += reward
            done = terminated or truncated

    return total_energy / episodes, total_reward / episodes

def main():
    EPISODES = 5
    print(f"Running Comparison for {EPISODES} episodes...")

    # --- Rule-based ---
    print("Evaluating Rule-Based...")
    env_rule = CampusEnergyEnv(max_steps=168)
    rule_energy, rule_reward = run_rule_based(env_rule, episodes=EPISODES)

    # --- PPO ---
    print("Evaluating PPO Agent...")
    env_rl = CampusEnergyEnv(max_steps=168)
    model = PPO.load("models/ppo_energy_agent")

    rl_energies = []
    rl_rewards = []
    for _ in range(EPISODES):
        obs, _ = env_rl.reset()
        done = False
        ep_energy = 0.0
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env_rl.step(action)
            ep_energy += info["energy"]
            ep_reward += reward
            done = terminated or truncated
        rl_energies.append(ep_energy)
        rl_rewards.append(ep_reward)

    rl_energy = np.mean(rl_energies)
    rl_reward = np.mean(rl_rewards)

    # --- Results ---
    print("\n" + "="*40)
    print(f"{'Method':<15} {'Avg Energy':<15} {'Avg Reward':<15}")
    print("-" * 40)
    print(f"{'Rule-based':<15} {rule_energy:<15.2f} {rule_reward:<15.2f}")
    print(f"{'PPO':<15} {rl_energy:<15.2f} {rl_reward:<15.2f}")
    print("="*40)

    if rule_energy > 0:
        improvement = (rule_energy - rl_energy) / rule_energy * 100
        print(f"\nEnergy reduction: {improvement:.1f}% (Target: 20-25%)")

    # --- Plot ---
    labels = ["Rule-based", "PPO"]
    energies = [rule_energy, rl_energy]
    plt.figure(figsize=(8, 6))
    plt.bar(labels, energies, color=["gray", "green"])
    plt.ylabel("Average Energy per Episode")
    plt.title("RL vs Rule-Based Energy Consumption")
    
    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/rl_vs_rule.png")
    print("\nPlot saved to reports/rl_vs_rule.png")

if __name__ == "__main__":
    main() 