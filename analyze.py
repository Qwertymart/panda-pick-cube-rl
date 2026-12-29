"""Пересчитать результаты из JSON, консольных журналов и событий TensorBoard."""
import csv
import json
import re
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from train import ROOT, RUNS

RESULTS = ROOT / "results"


def save_csv(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    RESULTS.mkdir(exist_ok=True)
    summary, episodes, curves = [], [], []
    for name in RUNS:
        path = ROOT / "experiments" / name
        info = json.loads((path / "inference.json").read_text())
        model = ROOT / info["checkpoint"]
        with ZipFile(model) as z:
            assert z.testzip() is None and any(k.endswith("/data.pkl") for k in z.namelist())
        assert info["seed_start"] == 42 and info["threshold_m"] == 0.05
        assert [x["episode"] for x in info["episodes"]] == list(range(1, 11))
        for ep in info["episodes"]:
            assert ep["success"] == (ep["distance_m"] < info["threshold_m"])
            episodes.append(dict(run=name, seed=41+ep["episode"], **ep))
        assert info["successes"] == sum(x["success"] for x in info["episodes"])
        assert info["grasps"] == sum(x["grasp"] for x in info["episodes"])
        ev = EventAccumulator(str(model.parent), size_guidance={"scalars": 0}).Reload()
        for event in ev.Scalars("Training/mean_reward"):
            curves.append(dict(run=name, iteration=event.step, mean_reward=event.value))
        training = (path/"train.log").read_text()
        reward = float(re.findall(r"Mean reward:\s+([0-9.]+)", training)[-1])
        seconds = int(re.findall(r"Обучение завершено за (\d+)", training)[-1])
        if name == "baseline_500":
            seconds += summary[0]["seconds"]
        component = ev.Scalars("Episode/gripper_box")
        summary.append(dict(
            run=name, iterations=int(model.stem.split("_")[-1])+1, seconds=seconds,
            train_reward=reward, eval_reward=round(mean(x["reward"] for x in info["episodes"]), 2),
            grasps=info["grasps"], successes=info["successes"], sr=info["successes"]/10,
            distance_cm=round(mean(x["distance_m"] for x in info["episodes"])*100, 2),
            approach_first50=round(mean(e.value for e in component if e.step<50),4)
                if name!="baseline_500" else summary[0]["approach_first50"],
            checkpoint=info["checkpoint"]))
    save_csv("summary.csv", summary)
    save_csv("episodes.csv", episodes)
    save_csv("rewards.csv", curves)
    print(f"{len(summary)} моделей, {len(episodes)} эпизодов, {len(curves)} точек TensorBoard")
    for row in summary:
        print(row["run"],row["successes"],row["distance_cm"],row["train_reward"],row["seconds"])


if __name__ == "__main__":
    analyze()
