"""补晒旧版（双工位平涂容差）引擎与 API 测试。

运行：python -I tests/test_reprint.py
"""

from __future__ import annotations

import importlib.util
import io
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import dither as D  # noqa: E402
from app import reprint as R  # noqa: E402
from app import session as S  # noqa: E402
from app.server import app  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(name: str, cond: bool) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise AssertionError(name)


def load_case_builder():
    spec = importlib.util.spec_from_file_location(
        "make_reprint_case", os.path.join(ROOT, "sample", "make_reprint_case.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def demo_case():
    """演示用例（与 sample/make_reprint_case.py 完全一致）。"""

    mod = load_case_builder()
    gray = mod.build_gray()
    boxes = mod.BOXES
    n1, n2 = mod.NOMINALS
    sample, _ = D.dither_full(R.fill_image(gray, boxes, n1, n2))
    case = R.build_case(gray, sample, boxes, (n1, n2))
    return gray, sample, boxes, (n1, n2), case


def random_case(seed: int = 42):
    rng = np.random.default_rng(seed)
    h, w = 24, 18
    gray = np.clip(rng.integers(0, 256, (h, w)), 0, 255).astype(np.uint8)
    boxes = ((2, 2, 8, 8), (9, 10, 16, 17))
    g1, g2 = 100, 170
    sample, _ = D.dither_full(R.fill_image(gray, boxes, g1, g2))
    case = R.build_case(gray, sample, boxes, (g1, g2))
    return gray, sample, boxes, (g1, g2), case


# ---------------------------------------------------------------- 引擎
def test_constraints_match_bruteforce() -> None:
    """约束系判定 == 真实整图扩散（随机 300 对灰度交叉验证）。"""
    print("test_constraints_match_bruteforce")
    gray, sample, boxes, _, case = random_case()
    check("标称值核验通过", case.nominal_ok)
    rng = np.random.default_rng(1)
    feasible = 0
    for _ in range(300):
        g1 = int(rng.integers(0, 256))
        g2 = int(rng.integers(0, 256))
        pred = R.pair_ok(case, g1, g2)
        out, _ = D.dither_full(R.fill_image(gray, boxes, g1, g2))
        actual = bool(np.array_equal(out, sample))
        feasible += actual
        check(f"灰度对({g1},{g2}) 约束判定==真实扩散({actual})", pred == actual)
    print(f"    （300 对中 {feasible} 对真实可行，判定零偏差）")


def test_solver_matches_exhaustive() -> None:
    """求解器 == 约束系全网格穷举；当选矩形内每一对都经真实扩散验证。"""
    print("test_solver_matches_exhaustive")
    gray, sample, boxes, (n1, n2), case = demo_case()
    m1, m2 = 2, 2
    sol = R.solve_tolerances(case, n1, n2, m1, m2)
    check("演示用例有解", sol is not None)
    t1, t2, c1, c2, prod = sol
    check("演示用例结果 (8,6)", (t1, t2) == (8, 6))

    # 与全网格穷举（同一约束系）比对：乘积最大、同分 t1 较大
    best = None
    for a in range(m1, R.max_tol(n1) + 1):
        for b in range(m2, R.max_tol(n2) + 1):
            if R.range_ok(case, n1, n2, a, b):
                ca, cb = R.gray_count(n1, a), R.gray_count(n2, b)
                p = ca * cb
                if best is None or p > best[4] or (p == best[4] and a > best[0]):
                    best = (a, b, ca, cb, p)
    check("求解器与穷举一致", sol == best)

    # 当选矩形内每一对灰度：真实整图扩散逐像素复现留样
    total = bad = 0
    for g1 in range(n1 - t1, n1 + t1 + 1):
        for g2 in range(n2 - t2, n2 + t2 + 1):
            out, _ = D.dither_full(R.fill_image(gray, boxes, g1, g2))
            total += 1
            bad += not np.array_equal(out, sample)
    check(f"当选矩形 {total} 对全部复现留样", bad == 0)

    # 矩形外沿（t1+1 / t2+1）约束判不可行，且四角真实扩散确有失配
    for (a, b) in [(t1 + 1, t2), (t1, t2 + 1)]:
        check(f"外沿({a},{b})约束判不可行", not R.range_ok(case, n1, n2, a, b))
        corners_fail = False
        for g1 in (max(0, n1 - a), min(255, n1 + a)):
            for g2 in (max(0, n2 - b), min(255, n2 + b)):
                out, _ = D.dither_full(R.fill_image(gray, boxes, g1, g2))
                corners_fail |= not np.array_equal(out, sample)
        check(f"外沿({a},{b})四角真实扩散确有失配", corners_fail)


def test_no_exhaustive_diffusion() -> None:
    """求解不得逐对完整扩散：统计 dither_full 调用次数为常数（≤8）。"""
    print("test_no_exhaustive_diffusion")
    gray, sample, boxes, (n1, n2), _ = demo_case()
    sess = S.create_session(gray)
    R.attach_sample(sess, sample)

    calls = {"n": 0}
    orig = D.dither_full

    def spy(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    D.dither_full = spy
    try:
        r1 = R.solve(sess, boxes, (n1, n2), (2, 2))
        fresh = calls["n"]
        r2 = R.solve(sess, boxes, (n1, n2), (10, 2))   # 只改最小容差
        cached = calls["n"] - fresh
    finally:
        D.dither_full = orig
    check("首次求解成功", r1["ok"] and (r1["result"]["t1"], r1["result"]["t2"]) == (8, 6))
    check("复算求解成功", r2["ok"] and (r2["result"]["t1"], r2["result"]["t2"]) == (11, 4))
    check("只改最小容差时复用比对结论", r2["reused_comparison"] is True)
    # 首次 = 1 次标称核验 + 4 次角点证书；复算 = 仅 4 次角点证书
    check(f"首次求解扩散次数 {fresh} ≤ 8（非逐对）", fresh <= 8)
    check(f"复用结论重选扩散次数 {cached} ≤ 4", cached <= 4)
    print(f"    （首次 {fresh} 次、复用重选 {cached} 次；"
          f"若逐对完整扩散需 17×13=221 次以上）")


def test_failure_and_withdrawal() -> None:
    """失败分类（标称不符/容差无解）与旧结果撤下。"""
    print("test_failure_and_withdrawal")
    gray, sample, boxes, (n1, n2), _ = demo_case()
    sess = S.create_session(gray)
    R.attach_sample(sess, sample)

    ok = R.solve(sess, boxes, (n1, n2), (2, 2))
    check("先有成功结果", ok["ok"] and sess.reprint.result is not None)

    bad_nominal = R.solve(sess, boxes, (200, 100), (2, 2))
    check("标称值对不上留样", not bad_nominal["ok"]
          and bad_nominal["error"]["reason"] == "nominal_mismatch")
    check("失败后旧结果被撤下", sess.reprint.result is None
          and sess.reprint.error["reason"] == "nominal_mismatch")
    check("标称不符给出差异像素数", sess.reprint.error["detail"]["count"] > 0)

    unmet = R.solve(sess, boxes, (n1, n2), (15, 2))
    check("容差要求无法满足", not unmet["ok"]
          and unmet["error"]["reason"] == "tolerance_unmet")
    check("容差无解给出可达上限",
          sess.reprint.error["detail"]["max_t1_at_min_t2"] == 14)
    check("无解后旧结果仍为空", sess.reprint.result is None)

    # 换留样：撤下旧结果与比对结论
    R.attach_sample(sess, sample)
    st = sess.reprint
    check("换留样后结果/结论被撤下",
          st.result is None and st.error is None and st.case is None)

    # 改框或改标称值：重新建立比对结论（reused=False）
    again = R.solve(sess, boxes, (n1, n2), (2, 2))
    check("换留样后重新求解成功", again["ok"] and not again["reused_comparison"])
    moved = R.solve(sess, ((8, 62, 14, 63), (16, 63, 22, 64)), (n1, n2), (2, 2))
    check("改框后重新建立比对结论", not moved["reused_comparison"])


def test_cache_reuse_consistency() -> None:
    """只改最小容差时的复用结果 == 全新会话重算结果。"""
    print("test_cache_reuse_consistency")
    gray, sample, boxes, (n1, n2), _ = demo_case()
    sess = S.create_session(gray)
    R.attach_sample(sess, sample)
    R.solve(sess, boxes, (n1, n2), (2, 2))
    reused = R.solve(sess, boxes, (n1, n2), (10, 2))
    check("复用标记为真", reused["reused_comparison"] is True)

    sess2 = S.create_session(gray)
    R.attach_sample(sess2, sample)
    fresh = R.solve(sess2, boxes, (n1, n2), (10, 2))
    check("全新重算不标记复用", fresh["reused_comparison"] is False)
    check("复用结果与重算一致", reused["result"] == fresh["result"])


def test_validations() -> None:
    """留样与框/标称值/容差校验。"""
    print("test_validations")
    gray, sample, boxes, (n1, n2), _ = demo_case()
    sess = S.create_session(gray)

    def expect_err(fn, kw):
        try:
            fn()
        except R.ReprintError:
            return True
        return False

    check("尺寸不符的留样被拒", expect_err(
        lambda: R.attach_sample(sess, np.zeros((32, 32), np.uint8)), "size"))
    check("非纯黑白留样被拒", expect_err(
        lambda: R.attach_sample(sess, np.full((64, 64), 128, np.uint8)), "bw"))
    big = S.create_session(np.zeros((100, 100), np.uint8))
    check("会话原图超 64 被拒", expect_err(
        lambda: R.attach_sample(big, np.zeros((100, 100), np.uint8)), "side"))
    R.attach_sample(sess, sample)
    check("未传留样不能求解", expect_err(
        lambda: R.solve(S.create_session(gray), boxes, (n1, n2), (2, 2)), "nosample"))
    check("重叠框被拒", expect_err(
        lambda: R.solve(sess, ((8, 62, 14, 63), (10, 62, 20, 63)), (n1, n2), (2, 2)),
        "overlap"))
    check("越界框被拒", expect_err(
        lambda: R.solve(sess, ((8, 62, 14, 63), (60, 63, 65, 64)), (n1, n2), (2, 2)),
        "bounds"))
    check("标称超 255 被拒", expect_err(
        lambda: R.solve(sess, boxes, (300, 100), (2, 2)), "nominal"))
    check("负容差被拒", expect_err(
        lambda: R.solve(sess, boxes, (n1, n2), (-1, 2)), "tol"))
    # 计数与上限
    check("gray_count 边界", R.gray_count(0, 5) == 6 and R.gray_count(255, 5) == 6
          and R.gray_count(128, 3) == 7)
    check("max_tol", R.max_tol(0) == 255 and R.max_tol(255) == 255
          and R.max_tol(100) == 155)


# ---------------------------------------------------------------- API
def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_api() -> None:
    print("test_api")
    client = app.test_client()
    gray, sample, boxes, (n1, n2), _ = demo_case()

    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_bytes(gray)), "g.png")},
                    content_type="multipart/form-data")
    check("上传原图 200", r.status_code == 200)
    sid = r.get_json()["session_id"]
    check("会话含 reprint 节", "reprint" in r.get_json()
          and r.get_json()["reprint"]["has_sample"] is False)

    # 未传留样就求解
    r = client.post(f"/api/session/{sid}/reprint/solve",
                    json={"boxes": boxes, "nominals": [n1, n2], "min_tol": [2, 2]})
    check("未传留样求解 400", r.status_code == 400)

    # 留样校验：尺寸不符 / 非纯黑白 / 非 PNG
    r = client.post(f"/api/session/{sid}/reprint/sample",
                    data={"sample": (io.BytesIO(png_bytes(np.zeros((8, 8), np.uint8))), "s.png")},
                    content_type="multipart/form-data")
    check("尺寸不符留样 400", r.status_code == 400 and "同尺寸" in r.get_json()["error"])
    r = client.post(f"/api/session/{sid}/reprint/sample",
                    data={"sample": (io.BytesIO(png_bytes(np.full((64, 64), 128, np.uint8))), "s.png")},
                    content_type="multipart/form-data")
    check("非纯黑白留样 400", r.status_code == 400 and "纯黑白" in r.get_json()["error"])
    r = client.post(f"/api/session/{sid}/reprint/sample",
                    data={"sample": (io.BytesIO(b"notpng"), "s.png")},
                    content_type="multipart/form-data")
    check("非 PNG 留样 400", r.status_code == 400)

    # 正式登记留样
    r = client.post(f"/api/session/{sid}/reprint/sample",
                    data={"sample": (io.BytesIO(png_bytes(sample)), "s.png")},
                    content_type="multipart/form-data")
    check("留样登记 200", r.status_code == 200
          and r.get_json()["reprint"]["has_sample"] is True)
    img = client.get(f"/api/session/{sid}/reprint/sample/image")
    got = np.array(Image.open(io.BytesIO(img.data)).convert("L"))
    check("留样图可取且一致", img.status_code == 200 and np.array_equal(got, sample))

    # 框校验
    r = client.post(f"/api/session/{sid}/reprint/solve",
                    json={"boxes": [[8, 62, 14, 63], [10, 62, 20, 63]],
                          "nominals": [n1, n2], "min_tol": [2, 2]})
    check("重叠框 400", r.status_code == 400 and "重叠" in r.get_json()["error"])

    # 求解成功
    r = client.post(f"/api/session/{sid}/reprint/solve",
                    json={"boxes": boxes, "nominals": [n1, n2], "min_tol": [2, 2]})
    data = r.get_json()
    check("求解 200 且有解", r.status_code == 200 and data["ok"] is True)
    res = data["result"]
    check("结果 (t1=8,t2=6,乘积221)",
          (res["t1"], res["t2"], res["product"]) == (8, 6, 221))
    check("灰度区间正确", res["range1"] == [232, 248] and res["range2"] == [94, 106])
    check("首次求解未复用", data["reused_comparison"] is False)

    # 只改最小容差 → 复用
    r = client.post(f"/api/session/{sid}/reprint/solve",
                    json={"boxes": boxes, "nominals": [n1, n2], "min_tol": [10, 2]})
    data = r.get_json()
    check("提高最低要求后 (t1=11,t2=4)",
          data["ok"] and (data["result"]["t1"], data["result"]["t2"]) == (11, 4))
    check("复用已有比对结论", data["reused_comparison"] is True)

    # 标称值对不上留样
    r = client.post(f"/api/session/{sid}/reprint/solve",
                    json={"boxes": boxes, "nominals": [200, 100], "min_tol": [2, 2]})
    data = r.get_json()
    check("标称不符分类正确", not data["ok"]
          and data["error"]["reason"] == "nominal_mismatch")
    check("旧结果已撤下", data["session"]["reprint"]["result"] is None)

    # 容差要求无法满足
    r = client.post(f"/api/session/{sid}/reprint/solve",
                    json={"boxes": boxes, "nominals": [n1, n2], "min_tol": [15, 2]})
    data = r.get_json()
    check("容差无解分类正确", not data["ok"]
          and data["error"]["reason"] == "tolerance_unmet")
    check("无解说明含可达上限", "至多 14" in data["error"]["message"])
    r = client.get(f"/api/session/{sid}")
    check("查询会话确认结果为空、错误在册",
          r.get_json()["reprint"]["result"] is None
          and r.get_json()["reprint"]["error"]["reason"] == "tolerance_unmet")

    # 换留样撤下一切
    r = client.post(f"/api/session/{sid}/reprint/sample",
                    data={"sample": (io.BytesIO(png_bytes(sample)), "s.png")},
                    content_type="multipart/form-data")
    rp = r.get_json()["reprint"]
    check("换留样后结果与错误清空",
          rp["result"] is None and rp["error"] is None and rp["has_sample"] is True)


if __name__ == "__main__":
    test_constraints_match_bruteforce()
    test_solver_matches_exhaustive()
    test_no_exhaustive_diffusion()
    test_failure_and_withdrawal()
    test_cache_reuse_consistency()
    test_validations()
    test_api()
    print("\n补晒旧版全部测试通过 ✔")
