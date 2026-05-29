"""Multi-seed analysis: SEED=42 vs SEED=123, USE_CONTACT=0 vs 1."""
import json
from pathlib import Path

LOGS = Path("/home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs")

# Map (seed, use_contact) -> json file
FILES = {
    (42, 0):  LOGS / "drawer_rl_nocontact.json",
    (42, 1):  LOGS / "drawer_rl_contact.json",
    (123, 0): LOGS / "drawer_rl_nocontact_seed123.json",
    (123, 1): LOGS / "drawer_rl_contact_seed123.json",
}

data = {}
for key, path in FILES.items():
    if path.exists():
        with open(path) as f:
            data[key] = json.load(f)
    else:
        print(f"WARN: missing {path}")

print("=" * 90)
print("MULTI-SEED COMPARISON (all 2000 iter runs)")
print("=" * 90)
print(f"{'seed':>6} {'config':>15} {'final_rew':>12} {'best_rew':>12} {'final_jnt':>12} {'best_jnt':>12}")
print("-" * 90)

stats = {}
for (seed, contact), d in sorted(data.items()):
    runs = d["iterations"]
    rewards = [r["mean_reward"] for r in runs]
    joints = [r["top_joint_pos"] for r in runs]
    s = {
        "final_rew": rewards[-1],
        "best_rew": max(rewards),
        "final_jnt": joints[-1],
        "best_jnt": max(joints),
    }
    stats[(seed, contact)] = s
    label = "contact" if contact else "nocontact"
    print(f"{seed:>6} {label:>15} {s['final_rew']:>12.4f} {s['best_rew']:>12.4f} {s['final_jnt']:>12.4f} {s['best_jnt']:>12.4f}")

# Aggregate across seeds
print()
print("=" * 90)
print("AGGREGATED ACROSS SEEDS (mean ± std)")
print("=" * 90)
seeds_present = sorted(set(s for (s, c) in data.keys()))
print(f"  Seeds used: {seeds_present}")
print()
print(f"{'metric':>15} {'no_contact (mean ± std)':>35} {'contact (mean ± std)':>35}")
print("-" * 90)
for metric in ["final_rew", "best_rew", "final_jnt", "best_jnt"]:
    nc_vals = [stats[(s, 0)][metric] for s in seeds_present if (s, 0) in stats]
    co_vals = [stats[(s, 1)][metric] for s in seeds_present if (s, 1) in stats]
    if not nc_vals or not co_vals:
        continue
    nc_mean = sum(nc_vals) / len(nc_vals)
    co_mean = sum(co_vals) / len(co_vals)
    nc_std = (sum((v - nc_mean)**2 for v in nc_vals) / len(nc_vals))**0.5
    co_std = (sum((v - co_mean)**2 for v in co_vals) / len(co_vals))**0.5
    print(f"{metric:>15} {nc_mean:>20.4f} ± {nc_std:.4f}      {co_mean:>20.4f} ± {co_std:.4f}")

# Key question: drawer touched in any run?
print()
print("=" * 90)
print("KEY QUESTION: did any run actually move the drawer?")
print("=" * 90)
for (seed, contact), d in sorted(data.items()):
    runs = d["iterations"]
    touched = [(r["iter"], r["top_joint_pos"], r["max_reward"])
               for r in runs if r["top_joint_pos"] > 0.001]
    label = f"seed={seed}, USE_CONTACT={contact}"
    if touched:
        print(f"  {label}: {len(touched)} iter(s) with top_joint > 0.001")
        for ci, tj, mr in touched[:5]:
            print(f"     iter {ci:>4}: top_joint={tj:.4f}, max_rew={mr:.4f}")
        if len(touched) > 5:
            print(f"     ... ({len(touched)-5} more)")
    else:
        print(f"  {label}: NEVER touched drawer")

# Plot
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    colors = {42: "C0", 123: "C1"}
    
    for (seed, contact), d in sorted(data.items()):
        iters = [r["iter"] for r in d["iterations"]]
        rew = [r["mean_reward"] for r in d["iterations"]]
        jnt = [r["top_joint_pos"] for r in d["iterations"]]
        label = f"SEED={seed}, USE_CONTACT={contact}"
        ls = "-" if contact == 0 else "--"
        lw = 1.5 if contact == 0 else 2.0
        axes[0].plot(iters, rew, ls, color=colors[seed], label=label, alpha=0.8, linewidth=lw)
        axes[1].plot(iters, jnt, ls, color=colors[seed], label=label, alpha=0.8, linewidth=lw)
    
    axes[0].set_xlabel("PPO iteration")
    axes[0].set_ylabel("mean reward / step")
    axes[0].set_title("Training reward curves (4 runs: 2 seeds × 2 contact configs)")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("PPO iteration")
    axes[1].set_ylabel("top-drawer joint position")
    axes[1].set_title("Drawer opening progress")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    out = LOGS / "drawer_rl_multiseed_comparison.png"
    plt.savefig(out, dpi=120)
    print(f"\n[PLOT] Saved to {out}")
except ImportError:
    print("\n[PLOT] matplotlib not available")
