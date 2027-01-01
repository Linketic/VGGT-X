"""Render and score the saved test views of a completed 3DGS run."""

import argparse
import json
from pathlib import Path

import yaml

from gs_train import SceneParser, evaluate_test_views, load_final_splats, trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed training output directory")
    run = parser.parse_args().run.resolve()
    summary = json.loads((run / "summary.json").read_text())
    poses = json.loads((run / "test_poses.json").read_text())
    # gsplat writes Python-specific YAML tags. Only read scalar configuration values.
    settings = yaml.load((run / "cfg.yml").read_text(), Loader=yaml.BaseLoader)
    data = Path(settings["data_dir"]).relative_to(settings["result_dir"])
    cfg = trainer.Config(
        data_dir=str(run / data), result_dir=str(run / "evaluation"),
        data_factor=int(settings["data_factor"]), test_every=int(settings["test_every"]),
        antialiased=settings["antialiased"] == "true", packed=settings["packed"] == "true",
        sh_degree=int(settings["sh_degree"]), near_plane=float(settings["near_plane"]),
        far_plane=float(settings["far_plane"]), lpips_net=settings["lpips_net"],
        normalize_world_space=False, disable_viewer=True, disable_video=True,
    )
    trainer.Parser = SceneParser
    runner = trainer.Runner(0, 0, 1, cfg)
    indices = runner.valset.indices
    names = [runner.parser.image_names[i] for i in indices]
    if set(names) != poses.keys():
        raise ValueError("The current COLMAP test split differs from the saved test poses.")
    runner.parser.camtoworlds[indices] = [poses[name] for name in names]
    step = summary["train_steps"] - 1
    load_final_splats(runner, run, step, summary["gpus"])
    evaluate_test_views(runner, step)


if __name__ == "__main__":
    main()
