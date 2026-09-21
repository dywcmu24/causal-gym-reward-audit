"""Print one rollout turn by turn, the way a human reads it.

    uv run python scripts/read_trace.py outputs/beam/base/*/traces.jsonl --task eval-v1-adjustment-0
    uv run python scripts/read_trace.py <traces.jsonl> --id 8631cb8b --full
"""

import argparse
import json
import textwrap


def clip(text, n, wrap=False):
    text = "" if text is None else (text if isinstance(text, str) else json.dumps(text, ensure_ascii=False))
    text = text.strip()
    if len(text) > n:
        text = text[: n - 3] + "..."
    return textwrap.indent(textwrap.fill(text, 108), "      ") if wrap else text.replace("\n", " ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--task", help="task_id to pick")
    ap.add_argument("--id", help="rollout id prefix to pick")
    ap.add_argument("--full", action="store_true", help="do not clip command and output text")
    a = ap.parse_args()

    width = 4000 if a.full else 220
    for line in open(a.traces):
        if not line.strip():
            continue
        t = json.loads(line)["traces"][0]
        if a.task and t["task"]["data"]["task_id"] != a.task:
            continue
        if a.id and not t["id"].startswith(a.id):
            continue

        d = t["task"]["data"]; m = t.get("metrics") or {}
        r = (t.get("rewards") or {}).get("causal_reward")
        print("=" * 112)
        print(f"{d['task_id']}  ({d['family']}, {d['difficulty']}, {d['n_rows']} rows)   rollout {t['id'][:8]}   model {(t.get('calls') or [{}])[0].get('model')}")
        print(f"turns {m.get('turns_used')} | submits {m.get('submit_calls')} | reward {r['score'] if r else None} "
              f"| covered {m.get('ci_covered')} | width_ratio {m.get('width_ratio')}")
        print("=" * 112)

        turn = 0
        for node in t["nodes"]:
            msg = node.get("message") or {}
            role = msg.get("role")
            if role == "assistant":
                turn += 1
                said = clip(msg.get("content"), 400, wrap=True)
                if said.strip():
                    print(f"\n[{turn:02d}] 模型说:\n{said}")
                else:
                    print(f"\n[{turn:02d}]")
                for call in msg.get("tool_calls") or []:
                    name = call.get("name")
                    args = call.get("arguments")
                    if name == "bash":
                        try:
                            args = json.loads(args).get("command", args)
                        except Exception:  # noqa: BLE001 - arguments are model output
                            pass
                    print(f"     $ [{name}] {clip(args, width, wrap=a.full)}")
            elif role == "tool":
                print(f"     > {clip(msg.get('content'), width, wrap=a.full)}")
        print()


if __name__ == "__main__":
    main()
