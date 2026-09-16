import json
import sys

def load_episodes(path):
    episodes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            episodes.append(json.loads(line))
    return episodes

def count_tool_calls(nodes):
    total = 0
    submits = 0
    for node in nodes:
        message = node["message"]
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            total += 1
            if call.get("name") == "submit_answer":
                submits += 1
    return total, submits

def summarize(episode):
    trace = episode["traces"][0]
    reward = trace["rewards"]["causal_reward"]["score"]
    metrics = trace["metrics"]
    tools, submits = count_tool_calls(trace["nodes"])
    return {
        "task": trace["task"]["data"]["name"],
        "reward": reward,
        "covered": metrics.get("ci_covered"),
        "ci_width": metrics.get("ci_width"),
        "turns": metrics.get("turns_used"),
        "tool_calls": tools,
        "submits": submits,
    }

def main():
    if len(sys.argv) != 2:
        print("用法: python trace_stats.py <traces.jsonl>")
        sys.exit(1)
    episodes = load_episodes(sys.argv[1])
    rows = [summarize(ep) for ep in episodes]
    print(f"{'task':<24} {'reward':>7} {'cov':>4} {'width':>7} {'turns':>5} {'tools':>5} {'submits':>7}")
    for r in rows:
        print(
            f"{r['task']:<24} {r['reward']:>7.3f} {r['covered']:>4.0f} "
            f"{r['ci_width']:>7.3f} {r['turns']:>5.0f} {r['tool_calls']:>5d} {r['submits']:>7d}"
        )

    if rows:
        mean_reward = sum(r["reward"] for r in rows) / len(rows)
        print(f"\n{len(rows)} episodes, mean reward {mean_reward:.3f}")


if __name__ == "__main__":
    main()