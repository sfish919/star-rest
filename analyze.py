import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

log_dir = "./sappo_checkpoints/logs"
output_dir = "./analyze_output"
os.makedirs(output_dir, exist_ok=True)

def load_scalar_from_event(event_acc, tag, max_ep=250):
    """
    从 event 文件中读取某个 scalar tag 下的数据
    返回 (steps, values)
    """
    if tag not in event_acc.Tags().get('scalars', []):
        print(f"[WARN] Tag '{tag}' not found in log.")
        return [], []
    
    events = event_acc.Scalars(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]

    # ---- 只保留前 max_ep 个 ----
    steps = steps[:max_ep]
    values = values[:max_ep]

    return steps, values


def plot_metric(steps, values, title, ylabel, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(steps, values, linewidth=1.5)
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved plot: {save_path}")


def main():
    # 读取 logs 目录下的最新 event 文件
    event_files = [f for f in os.listdir(log_dir) if "events.out" in f]
    if len(event_files) == 0:
        print("No TensorBoard event files found!")
        return

    event_path = os.path.join(log_dir, event_files[-1])
    print(f"Loading TensorBoard logs from: {event_path}")

    # 加载事件文件
    event_acc = EventAccumulator(event_path)
    event_acc.Reload()

    # 读取需要的指标
    tags_to_plot = {
        "losses/value_loss": ("Value Loss", "v_loss"),
        "charts/episodic_return": ("Episodic Return", "episodic_return"),
        "charts/episodic_length": ("Episodic Length", "episodic_length"),
        "losses/policy_loss": ("Policy Loss", "policy_loss"),
        "losses/entropy": ("Entropy", "entropy"),
    }

    for tag, (title, ylabel) in tags_to_plot.items():
        steps, values = load_scalar_from_event(event_acc, tag)
        if len(values) > 0:
            save_path = os.path.join(output_dir, f"{ylabel}.png")
            plot_metric(steps, values, title, ylabel, save_path)


if __name__ == "__main__":
    main()
