"""生成“补晒旧版”演示用例（确定性，可重复运行）。

产出三个文件：
- sample/reprint_gray.png    会话原图（64×64，8 位灰度）
- sample/reprint_sample.png  留样（两框填标称灰度后整图 Floyd–Steinberg 扩散的纯黑白 PNG）
- sample/reprint_case.json   框坐标、标称值与演示剧本（两组最小容差 + 失败演示参数）

用例设计（求解细节见 app/reprint.py 的文档字符串）：
- 两个工位框位于图底两行（平涂灰 30 的底带内），框 2 在框 1 的误差尾流锥内，
  于是一边容差放宽会压缩另一边的可行域，能演示“提高一个工位最低要求，
  两边容差此消彼长”；
- 生成后自检：求解结果必须与剧本注释一致，否则报错退出。

运行：python sample/make_reprint_case.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import dither as D  # noqa: E402
from app import reprint as R  # noqa: E402

W = H = 64
FLAT_GRAY = 30                       # 底带（框与尾流所在行）平涂灰度
BOXES = ((8, 62, 14, 63), (15, 63, 21, 64))   # 工位框1（行62）、工位框2（行63）
NOMINALS = (240, 100)                # 两框标称灰度
SCENARIO_LOW = (2, 2)                # 剧本一：两边最低要求都低
SCENARIO_HIGH = (10, 2)              # 剧本二：提高工位1的最低要求到 10
SCENARIO_UNMET = (15, 2)             # 失败演示：工位1最低要求超出可行域
BAD_NOMINALS = (200, 100)            # 失败演示：与留样对不上的标称值


def build_gray() -> np.ndarray:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    gray = 120 + 40 * np.sin(xx / 6.0) + 30 * np.cos(yy / 8.0)
    gray += rng.normal(0, 8, (H, W))
    gray = np.clip(gray, 0, 255).round().astype(np.uint8)
    gray[62:64, :] = FLAT_GRAY
    return gray


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    gray = build_gray()
    n1, n2 = NOMINALS
    sample, _ = D.dither_full(R.fill_image(gray, BOXES, n1, n2))
    assert set(np.unique(sample).tolist()).issubset({0, 255})

    # 自检：求解结果须与剧本一致
    case = R.build_case(gray, sample, BOXES, NOMINALS)
    assert case.nominal_ok, "标称值应当能复现留样"
    low = R.solve_tolerances(case, n1, n2, *SCENARIO_LOW)
    high = R.solve_tolerances(case, n1, n2, *SCENARIO_HIGH)
    assert low is not None and (low[0], low[1]) == (8, 6), f"剧本一结果异常: {low}"
    assert high is not None and (high[0], high[1]) == (11, 4), f"剧本二结果异常: {high}"
    assert R.solve_tolerances(case, n1, n2, *SCENARIO_UNMET) is None, "剧本三应无解"

    gray_path = os.path.join(out_dir, "reprint_gray.png")
    sample_path = os.path.join(out_dir, "reprint_sample.png")
    Image.fromarray(gray, mode="L").save(gray_path, format="PNG", optimize=True)
    Image.fromarray(sample, mode="L").save(sample_path, format="PNG", optimize=True)

    spec = {
        "gray_png": "sample/reprint_gray.png",
        "sample_png": "sample/reprint_sample.png",
        "width": W,
        "height": H,
        "boxes": [list(b) for b in BOXES],
        "nominals": list(NOMINALS),
        "scenario_low": {
            "min_tol": list(SCENARIO_LOW),
            "expect": {"t1": low[0], "t2": low[1],
                       "count1": low[2], "count2": low[3], "product": low[4]},
        },
        "scenario_high": {
            "min_tol": list(SCENARIO_HIGH),
            "expect": {"t1": high[0], "t2": high[1],
                       "count1": high[2], "count2": high[3], "product": high[4]},
        },
        "scenario_unmet": {"min_tol": list(SCENARIO_UNMET)},
        "scenario_bad_nominal": {"nominals": list(BAD_NOMINALS),
                                 "min_tol": list(SCENARIO_LOW)},
    }
    json_path = os.path.join(out_dir, "reprint_case.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)

    print(f"原图  {gray_path}（{W}x{H}）")
    print(f"留样  {sample_path}（纯黑白）")
    print(f"剧本  {json_path}")
    print(f"  低要求 min_tol={SCENARIO_LOW} -> t1=±{low[0]}, t2=±{low[1]}, 乘积 {low[4]}")
    print(f"  提要求 min_tol={SCENARIO_HIGH} -> t1=±{high[0]}, t2=±{high[1]}, 乘积 {high[4]}")
    print(f"  无解演示 min_tol={SCENARIO_UNMET} -> 容差要求无法满足")


if __name__ == "__main__":
    main()
