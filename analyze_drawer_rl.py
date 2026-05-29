"""Analyze and plot USE_CONTACT=0 vs USE_CONTACT=1 RL training results."""
import json
import sys
from pathlib import Path

LOGS = Path("/home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs")

NOCONTACT = LOGS / "drawer_rl_nocontact.json"
CONTACT = LOGS / "drawer_rl_contact.json"

with open(NOCONTACT) as f:
    nc = json.load(f)
with open(CONTACT) as f:
    co = json.load(f)

print("=" * 80)
print("CONFIG COMPARISON")
print("=" * 80)
print(f"{'param':<25} {'no_contact':<25} {'contact':<25}")
print("-" * 80)
for k in nc["config"]:
    v1 = nc["config"][k]
    v2 = co["config"][k]
    marker = "  <- DIFFERENT" if v1 != v2 else ""
    print(f"{k:<25} {str(v1):<25} {str(v2):<25}{marker}")

print()
print("=" * 80)
print("TRAINING CURVES (every 5 iterations)")
print("=" * 80)
print(f"{'iter':>6} | {'nc.mean_rew':>12} {'nc.max_rew':>12} {'nc.top_jnt':>10} | {'co.mean_rew':>12} {'co.max_rew':>12} {'co.top_jnt':>10}")
print("-" * 100)
for i in range(0, len(nc["iterations"]), 5):
    n = nc["iterations"][i]
    c = co["iterations"][i] if i < len(co["iterations"]) else {"mean_reward": 0, "max_reward": 0, "top_joint_pos": 0}
    print(f"{n['iter']:>6} | {n['mean_reward']:>12.4f} {n['max_reward']:>12.4f} {n['top_joint_pos']:>10.4f} | "
          f"{c['mean_reward']:>12.4f} {c['max_reward']:>12.4f} {c['top_joint_pos']:>10.4f}")

# Last iteration
i = len(nc["iterations"]) - 1
n = nc["iterations"][i]
c = co["iterations"][i] if i < len(co["iterations"]) else None
print(f"{n['iter']:>6} | {n['mean_reward']:>12.4f} {n['max_reward']:>12.4f} {n['top_joint_pos']:>10.4f}", end=" | ")
if c is not None:
    print(f"{c['mean_reward']:>12.4f} {c['max_reward']:>12.4f} {c['top_joint_pos']:>10.4f}")
else:
    print("N/A")

print()
print("=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)

def stats(runs):
    rewards = [it["mean_reward"] for it in runs]
    joints = [it["top_joint_pos"] for it in runs]
    return {
        "initial_reward": rewards[0],
        "final_reward": rewards[-1],
        "best_reward": max(rewards),
        "mean_reward": sum(rewards) / len(rewards),
        "final_top_joint": joints[-1],
        "best_top_joint": max(joints),
    }

nc_stats = stats(nc["iterations"])
co_stats = stats(co["iterations"])

print(f"{'metric':<22} {'no_contact':>15} {'contact':>15} {'delta':>15}")
print("-" * 70)
for k in nc_stats:
    v1, v2 = nc_stats[k], co_stats[k]
    delta = v2 - v1
    print(f"{k:<22} {v1:>15.4f} {v2:>15.4f} {delta:>+15.4f}")

# Try matplotlib plot
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    iters_nc = [it["iter"] for it in nc["iterations"]]
    rew_nc = [it["mean_reward"] for it in nc["iterations"]]
    joint_nc = [it["top_joint_pos"] for it in nc["iterations"]]
    
    iters_co = [it["iter"] for it in co["iterations"]]
    rew_co = [it["mean_reward"] for it in co["iterations"]]
    joint_co = [it["top_joint_pos"] for it in co["iterations"]]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(iters_nc, rew_nc, label="USE_CONTACT=0 (no contact in obs)", marker="o", markersize=3)
    ax1.plot(iters_co, rew_co, label="USE_CONTACT=1 (contact in obs)", marker="s", markersize=3)
    ax1.set_xlabel("PPO iteration")
    ax1.set_ylabel("mean reward per step")
    ax1.set_title("Training reward curves\nOpenDrawer (L90K1, DoublePiper-Abs)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    ax2.plot(iters_nc, joint_nc, label="USE_CONTACT=0", marker="o", markersize=3)
    ax2.plot(iters_co, joint_co, label="USE_CONTACT=1", marker="s", markersize=3)
    ax2.set_xlabel("PPO iteration")
    ax2.set_ylabel("top-drawer joint position (mean across envs)")
    ax2.set_title("Drawer opening progress\n(success = joint > 0.99)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    out_path = LOGS / "drawer_rl_comparison.png"
    plt.savefig(out_path, dpi=150)
    print(f"\n[PLOT] Saved to {out_path}")
except ImportError:
    print("\n[PLOT] matplotlib not available, skipping plot")
