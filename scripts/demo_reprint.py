#!/usr/bin/env python3
"""补晒旧版演示：提高一个工位的最低要求，观察两边容差怎样变。

前置：docker compose up --build -d （或本地 python -m app.server）
运行：python3 scripts/demo_reprint.py [base_url]     默认 http://127.0.0.1:8000

演示流程（数据来自 sample/reprint_case.json，由 sample/make_reprint_case.py 生成）：
1. 上传会话原图（64×64 灰度）→ 上传留样（同尺寸纯黑白 PNG）；
2. 两工位最低要求都低 (2,2)：求解两边容差档位；
3. 只把工位1的最低要求提高到 10：复用已有图像比对结论重选，
   观察工位1容差被迫升档、工位2容差被压缩；
4. 两类无解演示：标称值对不上留样 / 容差要求无法满足，旧结果均被撤下。
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def http(method: str, path: str, body: bytes | None = None,
         headers: dict | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(BASE + path, data=body, method=method,
                                 headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def post_png(path: str, field: str, png_path: str) -> tuple[int, dict]:
    with open(png_path, "rb") as f:
        data = f.read()
    boundary = "----reprint-demo-boundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; '
        f'filename="{os.path.basename(png_path)}"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return http("POST", path, body,
                {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def post_json(path: str, obj: dict) -> tuple[int, dict]:
    return http("POST", path, json.dumps(obj).encode(),
                {"Content-Type": "application/json"})


def show_result(tag: str, resp: dict) -> None:
    if resp.get("ok"):
        r = resp["result"]
        reused = "（复用已有比对结论）" if resp.get("reused_comparison") else "（新建比对结论）"
        print(f"  {tag}: 工位1 容差 ±{r['t1']}（灰度 {r['range1'][0]}–{r['range1'][1]}，"
              f"{r['count1']} 个） | 工位2 容差 ±{r['t2']}（灰度 {r['range2'][0]}–{r['range2'][1]}，"
              f"{r['count2']} 个） | 乘积 {r['product']} {reused}")
    else:
        err = resp.get("error") or {}
        print(f"  {tag}: 无解[{err.get('reason')}] {err.get('message')}")


def main() -> None:
    with open(os.path.join(ROOT, "sample", "reprint_case.json"), encoding="utf-8") as f:
        spec = json.load(f)

    code, health = http("GET", "/healthz")
    assert code == 200 and health.get("ok"), f"服务未就绪：{code} {health}"
    print(f"服务已就绪：{BASE}")

    # 1. 上传会话原图 + 留样
    code, sess = post_png("/api/upload", "image", os.path.join(ROOT, spec["gray_png"]))
    assert code == 200, sess
    sid = sess["session_id"]
    print(f"1) 会话原图已上传：{sess['width']}x{sess['height']}，session={sid[:8]}")

    code, resp = post_png(f"/api/session/{sid}/reprint/sample", "sample",
                          os.path.join(ROOT, spec["sample_png"]))
    assert code == 200, resp
    print("2) 留样已登记（64x64 纯黑白 PNG）")

    boxes = spec["boxes"]
    nominals = spec["nominals"]
    print(f"   工位框1={boxes[0]} 标称灰度 {nominals[0]}；"
          f"工位框2={boxes[1]} 标称灰度 {nominals[1]}")

    # 2. 低要求求解
    low = spec["scenario_low"]
    code, resp = post_json(f"/api/session/{sid}/reprint/solve",
                           {"boxes": boxes, "nominals": nominals,
                            "min_tol": low["min_tol"]})
    assert code == 200 and resp["ok"], resp
    print(f"3) 两工位最低要求 {low['min_tol']}：")
    show_result("低要求", resp)
    exp = low["expect"]
    got = resp["result"]
    assert (got["t1"], got["t2"]) == (exp["t1"], exp["t2"]), "与剧本预期不符"

    # 3. 只提高工位1的最低要求
    high = spec["scenario_high"]
    code, resp2 = post_json(f"/api/session/{sid}/reprint/solve",
                            {"boxes": boxes, "nominals": nominals,
                             "min_tol": high["min_tol"]})
    assert code == 200 and resp2["ok"], resp2
    print(f"4) 只把工位1最低要求提高到 {high['min_tol'][0]}（其余不变）：")
    show_result("提要求", resp2)
    exp = high["expect"]
    got2 = resp2["result"]
    assert (got2["t1"], got2["t2"]) == (exp["t1"], exp["t2"]), "与剧本预期不符"
    assert resp2["reused_comparison"] is True, "只改最小容差应复用比对结论"
    print(f"   变化：工位1 容差 ±{got['t1']} → ±{got2['t1']}（被迫升档满足最低要求），"
          f"工位2 容差 ±{got['t2']} → ±{got2['t2']}（可行域被压缩），"
          f"乘积 {got['product']} → {got2['product']}")

    # 4. 无解演示一：标称值对不上留样
    bad = spec["scenario_bad_nominal"]
    code, resp3 = post_json(f"/api/session/{sid}/reprint/solve",
                            {"boxes": boxes, "nominals": bad["nominals"],
                             "min_tol": bad["min_tol"]})
    assert code == 200 and not resp3["ok"] and resp3["error"]["reason"] == "nominal_mismatch", resp3
    print(f"5) 改用错误标称值 {bad['nominals']}：")
    show_result("标称不符", resp3)

    # 无解演示二：容差要求无法满足（旧结果被撤下）
    unmet = spec["scenario_unmet"]
    code, resp4 = post_json(f"/api/session/{sid}/reprint/solve",
                            {"boxes": boxes, "nominals": nominals,
                             "min_tol": unmet["min_tol"]})
    assert code == 200 and not resp4["ok"] and resp4["error"]["reason"] == "tolerance_unmet", resp4
    print(f"6) 把工位1最低要求提到 {unmet['min_tol'][0]}（超出可行域）：")
    show_result("容差无解", resp4)

    code, sess_now = http("GET", f"/api/session/{sid}")
    rp = sess_now["reprint"]
    assert rp["result"] is None and rp["error"]["reason"] == "tolerance_unmet"
    print("7) 无解后查询会话：result=null（旧结果已撤下），error 说明失败原因 ✔")

    print("\n演示完成 ✔")


if __name__ == "__main__":
    main()
