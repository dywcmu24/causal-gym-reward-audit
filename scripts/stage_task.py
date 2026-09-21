"""Write one task's sandbox files to a local folder so a human can open them.

The sandbox generates data.csv + README.md on the fly and is then destroyed, so nothing
persists. Generation is deterministic in (env key, task id, family, rows, difficulty), so
this reproduces byte-for-byte what the model saw. Also prints the hidden truth, which the
model never sees -- keep the output folder out of any sandbox.

    uv run python scripts/stage_task.py eval-v1-adjustment-0 --out /tmp/task
    uv run python scripts/stage_task.py --list
"""

import argparse
import pathlib

import causal_gym_arms.taskset as mod
from causal_gym.taskset import _pipeline, _truth, column_metadata, data_dictionary


def tasks(split: str = "eval-v1", n: int = 18):
    ts = mod.CausalGymArmsTaskset(mod.ArmsConfig(split=split, max_tasks=n))
    return {t.data.task_id: t for t in ts.load()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id", nargs="?", help="e.g. eval-v1-adjustment-0")
    ap.add_argument("--split", default="eval-v1")
    ap.add_argument("--n", type=int, default=18, help="how many tasks of the split to scan")
    ap.add_argument("--out", default="outputs/staged", help="folder to write data.csv + README.md into")
    ap.add_argument("--list", action="store_true", help="list task ids and exit")
    a = ap.parse_args()

    found = tasks(a.split, a.n)
    if a.list or not a.task_id:
        for k, t in found.items():
            print(f"{k:<26} family={t.data.family:<12} difficulty={t.data.difficulty:<7} rows={t.data.n_rows}")
        return

    task = found[a.task_id]
    d = task.data
    spec, frame, template, rename = _pipeline(task._env_key, d.task_id, d.family, d.n_rows, d.difficulty)
    out = pathlib.Path(a.out) / d.task_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.csv").write_text(frame.to_csv(index=False))
    (out / "README.md").write_text(
        data_dictionary(list(frame.columns), rename, template, d.n_rows, column_metadata(spec))
    )

    truth = _truth(task._env_key, d.task_id, d.family, d.n_rows, d.difficulty)
    ref = mod._reference_width(task._env_key, d.task_id, d.family, d.n_rows, d.difficulty)
    inverse = {renamed: original for original, renamed in rename.items()}
    (out / "ANSWER_KEY.txt").write_text(
        f"task            {d.task_id}  ({d.family}, {d.difficulty}, {d.n_rows} rows)\n"
        f"true effect     {truth}\n"
        f"reference width {ref}   (an honest 90% interval is about this wide)\n"
        f"treatment col   {rename[spec.treatment]}\n"
        f"outcome col     {rename[spec.outcome]}\n"
        f"roles (hidden)  {column_metadata(spec)}\n"
        f"renamed from    {inverse}\n"
        "\nThe model sees data.csv and README.md only. This file is the oracle side.\n"
    )
    print(f"wrote {out}/ : data.csv ({frame.shape[0]} rows x {frame.shape[1]} cols), README.md, ANSWER_KEY.txt")
    print(f"  open it:  open {out}")


if __name__ == "__main__":
    main()
