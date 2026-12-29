"""학습한 정책을 K1에 올릴 수 있는 폴더로 꺼낸다. 공식 정책과 입력, 출력, 형식이 같다.

  /mnt/data/cyclo_lab/.venv/bin/python training/export_policy.py <실행 폴더> <나올 폴더> [회차 ...] [--top 1.5]

회차마다 <나올 폴더>/<회차>/exported/policy.onnx, params/sim2real.yaml을 만든다.
"""
import argparse
from pathlib import Path

import onnx
import torch
import yaml
from onnx import numpy_helper

OFFICIAL = (Path(__file__).resolve().parent.parent
            / "external/ai_sapiens/ai_sapiens_sim2real/assets/k1/locomotion/velocity/walk_natural")


def export(checkpoint, out, top):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = onnx.load(str(OFFICIAL / "exported/policy.onnx"))
    for w in net.graph.initializer:
        new = saved["actor_state_dict"][w.name.replace("actor.", "mlp.")].numpy()
        assert list(new.shape) == list(w.dims), w.name
        w.CopyFrom(numpy_helper.from_array(new, w.name))
    (out / "exported").mkdir(parents=True, exist_ok=True)
    (out / "params").mkdir(exist_ok=True)
    onnx.save(net, str(out / "exported/policy.onnx"))
    cfg = yaml.safe_load((OFFICIAL / "params/sim2real.yaml").read_text())
    # 학습에서 준 명령 범위. top은 학습 기록의 Curriculum/top_speed에서 읽어 넘긴다.
    cfg["commands"]["base_velocity"]["ranges"].update(lin_vel_x=[-0.5, top], lin_vel_y=[-0.3, 0.3], ang_vel_z=[-1.0, 1.0])
    (out / "params/sim2real.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("steps", nargs="*")
    ap.add_argument("--top", type=float, default=1.5, help="그 회차에서 도달한 최고 속도 명령")
    args = ap.parse_args()
    for step in args.steps or sorted((p.stem[6:] for p in args.run.glob("model_*.pt")), key=int):
        export(args.run / f"model_{step}.pt", args.out / step, args.top)
        print(args.out / step)
