"""실제 대회 경기장. 주최 측 지오펜스 좌표로 트랙, 콘, 잔디밭을 만든다.

좌표는 공개 레포에 넣지 않는다. K1_KROS 폴더(기본 ~/k1_race_data/kros)에 KROS_centerline.csv,
KROS_inline_geo.txt, KROS_outline_geo.txt를 둔다.

  .venv/bin/python -m k1_race.field --map kros --races 12
  .venv/bin/python -m k1_race.field --map kros --video runs/kros.mp4

세계 좌표의 원점은 경기장 한가운데, x는 동쪽, y는 북쪽이다. 콘은 지오펜스 선 위에 2m마다 세운다고 가정했다.
땅의 높낮이와 푹신함은 지도에 없어서 가정이다.
"""
import os
from pathlib import Path

import numpy as np

from .track import Track, build_centerline

DATA = Path(os.environ.get("K1_KROS", Path.home() / "k1_race_data/kros"))
WIDTH = 1.8          # 중심선에서 달려도 되는 폭 [m]. 지오펜스는 가장 좁은 곳이 1.9m다
CONE_EVERY = 2.0
AREA = (46.0, 72.0)  # 잔디밭 크기 [m]
SOFT = 150.0         # 땅의 강성. 걸을 때 2~3cm 꺼진다


def load():
    """(중심선, 안쪽 경계, 바깥쪽 경계). 단위 m, 경기장 한가운데가 원점."""
    inner, outer = (np.loadtxt(DATA / f"KROS_{n}_geo.txt")[:, 1:3] for n in ("inline", "outline"))
    middle = (outer.min(0) + outer.max(0)) / 2
    line = np.loadtxt(DATA / "KROS_centerline.csv", delimiter=",", skiprows=1)[:, 5:7]
    return line - middle, inner - middle, outer - middle


def track(v_max=1.0):
    out = Track.new(build_centerline(load()[0]), WIDTH, WIDTH)
    out.speed_sectors[0]["v_max"] = v_max
    out.overtake_sectors[0]["allow"] = True
    return out


def cone_xy():
    """경계선을 따라 CONE_EVERY마다 세운 콘."""
    out = []
    for edge in load()[1:]:
        ring = np.vstack([edge, edge[:1]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))])
        at = np.linspace(0, s[-1], round(s[-1] / CONE_EVERY), endpoint=False)
        out.append(np.column_stack([np.interp(at, s, ring[:, k]) for k in (0, 1)]))
    return np.vstack(out)


def cones(line):
    """콘을 트랙 좌표 (s, d, 반지름)로. line.to_xy(s, d)가 콘 자리로 돌아온다."""
    s = np.arange(0, line.length, 0.01)
    at, yaw, out = line.to_xy(s), line.heading(s), []
    for p in cone_xy():
        rel = p - at
        along = np.abs(rel[:, 0] * np.cos(yaw) + rel[:, 1] * np.sin(yaw))
        k = int(np.argmin(along * 20 + np.hypot(*rel.T)))
        out.append((float(s[k]), float(-rel[k, 0] * np.sin(yaw[k]) + rel[k, 1] * np.cos(yaw[k])), 0.2))
    return out
