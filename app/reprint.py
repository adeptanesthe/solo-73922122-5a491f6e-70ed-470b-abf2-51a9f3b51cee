"""补晒旧版：双工位平涂底色的容差标定。

业务背景：补晒旧版时，两处平涂底色由不同工位校色。制版员在会话原图上
框两个不重叠的矩形，各填标称灰度 n_i 与工位所需最小容差 m_i；框外沿用
原图。要求：两工位各自在 [n_i±t_i]∩[0,255] 内任取整数灰度，整图按默认
Floyd–Steinberg 扩散后都必须与留样（黑白 PNG）逐像素一致。

为什么不必逐对完整扩散（核心数学）：
    Floyd–Steinberg 的校正灰度 a_p 在“落色被固定为留样 S”的前提下，
    是输入图 I 的仿射函数：
        a_p = I[p] + Σ_q w_{q→p} · (a_q − 255·S[q])
    而 I = base + g1·R1 + g2·R2（base=框外原图，R_i=矩形指示图），故
        a_p = α_p·g1 + β_p·g2 + γ_p
    α、β、γ 各由一次与引擎同序的线性传播求得（共 3 次，O(H·W)）。
    逐像素复现留样 ⟺ 对每个像素 p：
        S[p]=白 → a_p ≥ 128；S[p]=黑 → a_p < 128。
    于是 (g1,g2) 的可行域是半平面交（凸集）；矩形 [n1±t1]×[n2±t2]
    全在其中 ⟺ 4 个角都在其中 ⟺ 每条线性约束在最坏角处成立。

选解规则：t_i 取整数、≥ m_i，最大化两工位可用灰度个数之积 c1·c2
（c_i = |[n_i±t_i]∩[0,255]|），同分取 t1 较大者。求解对 t1 全扫描、
对 t2 二分（可行性随 t2 单调不增）。最后再用 4 次真实整图扩散核验
矩形四角（证书式验证，次数与区间大小无关）。

缓存约定（“图像比对结论”）：α/β/γ 约束系、标称核验结论按
(留样 id, 框坐标, 标称值) 为键缓存；只改最小容差时直接复用重选，
换留样或改框/标称值时撤下旧结果并重建。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np

from . import dither as D

MAX_REPRINT_SIDE = 64
# 约束边界的浮点容差：理论值是二进有理数，float64 传播误差远小于 1e-6；
# 黑像素约束 a<128 为严格不等式，统一按 a ≤ 128−EPS 判定。
EPS = 1e-6


class ReprintError(ValueError):
    """补晒旧版参数/流程校验错误（HTTP 400）。"""


# ---------------------------------------------------------------- 线性传播
def _propagate(src: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """与 dither.dither_range 相同的扫描顺序、权重与边界处理，
    但落色被 ``offset`` 固定：e = a − offset。返回每像素校正灰度 a。

    热循环同样使用 Python float 列表，保证运算顺序与引擎一致。
    """

    h, w = src.shape
    a = np.zeros((h, w), dtype=np.float64)
    prev = [0.0] * w
    for r in range(h):
        cur = prev
        nxt = [0.0] * w
        src_row = src[r].tolist()
        off_row = offset[r].tolist()
        a_row = a[r]
        last = w - 1
        for c in range(w):
            av = src_row[c] + cur[c]
            a_row[c] = av
            e = av - off_row[c]
            if e == 0.0:
                continue
            if c < last:
                cur[c + 1] += e * D.W_RIGHT
            if c > 0:
                nxt[c - 1] += e * D.W_BELOW_LEFT
            nxt[c] += e * D.W_BELOW
            if c < last:
                nxt[c + 1] += e * D.W_BELOW_RIGHT
        prev = nxt
    return a


def fill_image(gray: np.ndarray, boxes: tuple, g1: int, g2: int) -> np.ndarray:
    """框外沿用原图，两框分别平涂 g1、g2。"""

    img = gray.copy()
    (x0, y0, x1, y1), (u0, v0, u1, v1) = boxes
    img[y0:y1, x0:x1] = g1
    img[v0:v1, u0:u1] = g2
    return img


# ---------------------------------------------------------------- 比对结论
@dataclass
class ReprintCase:
    """“图像比对结论”：复现留样 ⟺ 逐像素线性约束成立。"""

    alpha: np.ndarray          # a_p 对 g1 的系数
    beta: np.ndarray           # a_p 对 g2 的系数
    gamma: np.ndarray          # 常数项（框外原图 + 留样落色偏移）
    white: np.ndarray          # 留样白像素掩膜
    boxes: tuple
    nominals: tuple
    nominal_ok: bool
    nominal_diff: dict | None
    # 预拆正负号，供区间最坏角快速求值
    ap: np.ndarray = field(default=None, repr=False)
    an: np.ndarray = field(default=None, repr=False)
    bp: np.ndarray = field(default=None, repr=False)
    bn: np.ndarray = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.ap = np.maximum(self.alpha, 0.0)
        self.an = np.minimum(self.alpha, 0.0)
        self.bp = np.maximum(self.beta, 0.0)
        self.bn = np.minimum(self.beta, 0.0)


def build_case(
    gray: np.ndarray, sample: np.ndarray, boxes: tuple, nominals: tuple
) -> ReprintCase:
    """3 次线性传播建立约束系 + 1 次真实整图扩散核验标称值。"""

    h, w = gray.shape
    ind1 = np.zeros((h, w), dtype=np.float64)
    ind2 = np.zeros((h, w), dtype=np.float64)
    (x0, y0, x1, y1), (u0, v0, u1, v1) = boxes
    ind1[y0:y1, x0:x1] = 1.0
    ind2[v0:v1, u0:u1] = 1.0
    base = gray.astype(np.float64) * (1.0 - ind1 - ind2)
    zeros = np.zeros((h, w), dtype=np.float64)
    alpha = _propagate(ind1, zeros)
    beta = _propagate(ind2, zeros)
    white = sample >= D.THRESHOLD
    gamma = _propagate(base, np.where(white, 255.0, 0.0))

    n1, n2 = nominals
    out, _ = D.dither_full(fill_image(gray, boxes, n1, n2))
    diff = np.argwhere(out != sample)
    nominal_ok = diff.size == 0
    nominal_diff = None
    if not nominal_ok:
        nominal_diff = {
            "count": int(diff.shape[0]),
            "first_point": [int(diff[0][0]), int(diff[0][1])],
        }
    return ReprintCase(
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        white=white,
        boxes=boxes,
        nominals=nominals,
        nominal_ok=nominal_ok,
        nominal_diff=nominal_diff,
    )


# ---------------------------------------------------------------- 可行判定
def gray_count(nominal: int, tol: int) -> int:
    """可用灰度个数 |[n−t, n+t] ∩ [0,255]|。"""

    return min(255, nominal + tol) - max(0, nominal - tol) + 1


def max_tol(nominal: int) -> int:
    """容差上限：再大可用灰度集合也不再增长。"""

    return max(nominal, 255 - nominal)


def range_ok(case: ReprintCase, n1: int, n2: int, t1: int, t2: int) -> bool:
    """矩形 [n1±t1]×[n2±t2]（裁剪到 [0,255]）是否整个落在可行域内。

    线性约束在矩形上的最值必在角处取得，故只需按系数符号取最坏角。
    """

    lo1 = max(0, n1 - t1)
    hi1 = min(255, n1 + t1)
    lo2 = max(0, n2 - t2)
    hi2 = min(255, n2 + t2)
    amin = case.ap * lo1 + case.an * hi1 + case.bp * lo2 + case.bn * hi2 + case.gamma
    amax = case.ap * hi1 + case.an * lo1 + case.bp * hi2 + case.bn * lo2 + case.gamma
    if not bool(np.all(amin[case.white] >= D.THRESHOLD - EPS)):
        return False
    if not bool(np.all(amax[~case.white] < D.THRESHOLD - EPS)):
        return False
    return True


def pair_ok(case: ReprintCase, g1: int, g2: int) -> bool:
    """单对灰度是否复现留样（按约束系判定，供测试与穷举对照）。"""

    a = case.alpha * g1 + case.beta * g2 + case.gamma
    if not bool(np.all(a[case.white] >= D.THRESHOLD - EPS)):
        return False
    if not bool(np.all(a[~case.white] < D.THRESHOLD - EPS)):
        return False
    return True


# ---------------------------------------------------------------- 求解
def solve_tolerances(
    case: ReprintCase, n1: int, n2: int, m1: int, m2: int
) -> tuple | None:
    """返回 (t1, t2, count1, count2, product)；无可行档返回 None。

    t1 全扫描、t2 二分；可行性对 (t1,t2) 均单调不增。
    目标：count1·count2 最大；同分取 t1 较大者。
    """

    cap1, cap2 = max_tol(n1), max_tol(n2)
    if m1 > cap1 or m2 > cap2:
        return None
    if not range_ok(case, n1, n2, m1, m2):
        return None
    best = None
    for t1 in range(m1, cap1 + 1):
        if not range_ok(case, n1, n2, t1, m2):
            break  # t1 再大矩形只增不减，之后全不可行
        lo, hi = m2, cap2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if range_ok(case, n1, n2, t1, mid):
                lo = mid
            else:
                hi = mid - 1
        t2 = lo
        c1, c2 = gray_count(n1, t1), gray_count(n2, t2)
        prod = c1 * c2
        if best is None or prod > best[4] or (prod == best[4] and t1 > best[0]):
            best = (t1, t2, c1, c2, prod)
    return best


def tolerance_ceiling(case: ReprintCase, n1: int, n2: int, m1: int, m2: int) -> dict:
    """失败诊断：固定一边取最低要求时，另一边可达的最大容差。"""

    def max_feasible(fixed_side: int) -> int:
        # fixed_side=2：t2 固定在 m2，求 t1 的最大可行值；
        # fixed_side=1：t1 固定在 m1，求 t2 的最大可行值。
        lo, hi = -1, max_tol(n1 if fixed_side == 2 else n2)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            t1, t2 = (mid, m2) if fixed_side == 2 else (m1, mid)
            if range_ok(case, n1, n2, t1, t2):
                lo = mid
            else:
                hi = mid - 1
        return lo

    return {
        "required": [m1, m2],
        "max_t1_at_min_t2": max_feasible(2),
        "max_t2_at_min_t1": max_feasible(1),
    }


def certify_corners(
    gray: np.ndarray,
    sample: np.ndarray,
    boxes: tuple,
    n1: int,
    n2: int,
    t1: int,
    t2: int,
) -> bool:
    """证书式核验：矩形四角各做一次真实整图扩散（共 ≤4 次）。

    约束系为线性，四角可行 ⟹ 整矩形（含所有整数对）可行；
    此处用真实引擎复核四角，堵住浮点边界误差。
    """

    lo1 = max(0, n1 - t1)
    hi1 = min(255, n1 + t1)
    lo2 = max(0, n2 - t2)
    hi2 = min(255, n2 + t2)
    for g1 in (lo1, hi1):
        for g2 in (lo2, hi2):
            out, _ = D.dither_full(fill_image(gray, boxes, g1, g2))
            if not np.array_equal(out, sample):
                return False
    return True


# ---------------------------------------------------------------- 会话状态
@dataclass
class ReprintState:
    sample: np.ndarray | None = None   # 留样二值图（0/255）
    sample_id: str | None = None       # 每次上传留样生成新 id
    boxes: tuple | None = None
    nominals: tuple | None = None
    min_tol: tuple | None = None
    case: ReprintCase | None = None    # 图像比对结论缓存
    case_key: tuple | None = None      # (sample_id, boxes, nominals)
    result: dict | None = None         # 最近一次成功解
    error: dict | None = None          # 最近一次失败说明


def ensure_state(sess) -> ReprintState:
    st = getattr(sess, "reprint", None)
    if st is None:
        st = ReprintState()
        sess.reprint = st
    return st


def attach_sample(sess, arr: np.ndarray) -> None:
    """登记留样：校验同尺寸、≤64、纯黑白；换留样即撤下旧结果与比对结论。"""

    h, w = sess.gray.shape
    if arr.shape != (h, w):
        raise ReprintError(
            f"留样须与会话原图同尺寸（{w}x{h}），当前 {arr.shape[1]}x{arr.shape[0]}"
        )
    if h > MAX_REPRINT_SIDE or w > MAX_REPRINT_SIDE:
        raise ReprintError(
            f"补晒旧版要求宽高各至多 {MAX_REPRINT_SIDE} 像素，当前会话原图 {w}x{h}"
        )
    vals = np.unique(arr)
    if not set(vals.tolist()).issubset({0, 255}):
        raise ReprintError("留样必须是纯黑白 PNG（像素仅含 0 或 255）")
    with sess.lock:
        st = ensure_state(sess)
        st.sample = arr.copy()
        st.sample_id = uuid.uuid4().hex
        # 换留样：撤下旧结果与全部比对结论
        st.case = None
        st.case_key = None
        st.result = None
        st.error = None


def _validate_boxes(shape: tuple, boxes) -> tuple:
    h, w = shape
    try:
        (b1, b2) = boxes
        r1 = tuple(int(v) for v in b1)
        r2 = tuple(int(v) for v in b2)
    except (TypeError, ValueError) as exc:
        raise ReprintError(f"框坐标缺失或非法：{exc}") from exc
    for r in (r1, r2):
        if len(r) != 4:
            raise ReprintError("每框需要 4 个坐标 [x0,y0,x1,y1]")
        x0, y0, x1, y1 = r
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ReprintError(f"矩形越界或为空：{r}，图幅 {w}x{h}")
    a, b = r1, r2
    if not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]):
        raise ReprintError(f"两个矩形不得重叠：{a} 与 {b}")
    return (r1, r2)


def _validate_nominals(nominals) -> tuple:
    try:
        n1, n2 = (int(v) for v in nominals)
    except (TypeError, ValueError) as exc:
        raise ReprintError(f"标称灰度缺失或非法：{exc}") from exc
    for n in (n1, n2):
        if not (0 <= n <= 255):
            raise ReprintError(f"标称灰度须在 0..255：{n}")
    return (n1, n2)


def _validate_min_tol(min_tol) -> tuple:
    try:
        m1, m2 = (int(v) for v in min_tol)
    except (TypeError, ValueError) as exc:
        raise ReprintError(f"最小容差缺失或非法：{exc}") from exc
    for m in (m1, m2):
        if m < 0:
            raise ReprintError(f"最小容差不得为负：{m}")
    return (m1, m2)


def solve(sess, boxes, nominals, min_tol) -> dict:
    """求解两工位容差档位。返回 {ok, reused_comparison, result, error}。"""

    with sess.lock:
        st = ensure_state(sess)
        if st.sample is None:
            raise ReprintError("请先上传留样黑白 PNG")
        boxes = _validate_boxes(sess.gray.shape, boxes)
        n1, n2 = _validate_nominals(nominals)
        m1, m2 = _validate_min_tol(min_tol)
        st.boxes, st.nominals, st.min_tol = boxes, (n1, n2), (m1, m2)

        key = (st.sample_id, boxes, (n1, n2))
        if st.case is not None and st.case_key == key:
            reused = True           # 只改最小容差：复用已有图像比对结论
            case = st.case
        else:                       # 换留样/改框/改标称：重建比对结论
            reused = False
            case = build_case(sess.gray, st.sample, boxes, (n1, n2))
            st.case, st.case_key = case, key

        # 无论成败，先撤下旧结果
        st.result = None
        st.error = None

        if not case.nominal_ok:
            d = case.nominal_diff
            st.error = {
                "reason": "nominal_mismatch",
                "message": (
                    "标称值对不上留样：按标称灰度整图扩散后与留样有 "
                    f"{d['count']} 处像素不同（首个差异在第 {d['first_point'][0] + 1} 行 "
                    f"第 {d['first_point'][1] + 1} 列），请核对两框标称灰度。"
                ),
                "detail": d,
            }
            return {"ok": False, "reused_comparison": reused,
                    "result": None, "error": st.error}

        sol = solve_tolerances(case, n1, n2, m1, m2)
        if sol is None:
            diag = tolerance_ceiling(case, n1, n2, m1, m2)
            st.error = {
                "reason": "tolerance_unmet",
                "message": (
                    f"容差要求无法满足：工位1要求 ≥{m1}、工位2要求 ≥{m2}；"
                    f"实测工位2取 {m2} 时工位1至多 {diag['max_t1_at_min_t2']}，"
                    f"工位1取 {m1} 时工位2至多 {diag['max_t2_at_min_t1']}。"
                ),
                "detail": diag,
            }
            return {"ok": False, "reused_comparison": reused,
                    "result": None, "error": st.error}

        t1, t2, c1, c2, prod = sol
        # 证书式四角核验；浮点边界极端情形下回退收缩（理论上是安全网）
        while not certify_corners(sess.gray, st.sample, boxes, n1, n2, t1, t2):
            if t2 > m2:
                t2 -= 1
            elif t1 > m1:
                t1 -= 1
            else:
                st.error = {
                    "reason": "tolerance_unmet",
                    "message": "容差要求无法满足：角点核验未通过。",
                    "detail": {"required": [m1, m2]},
                }
                return {"ok": False, "reused_comparison": reused,
                        "result": None, "error": st.error}
            c1, c2 = gray_count(n1, t1), gray_count(n2, t2)
            prod = c1 * c2

        st.result = {
            "t1": t1,
            "t2": t2,
            "range1": [max(0, n1 - t1), min(255, n1 + t1)],
            "range2": [max(0, n2 - t2), min(255, n2 + t2)],
            "count1": c1,
            "count2": c2,
            "product": prod,
            "certified_corners": True,
        }
        return {"ok": True, "reused_comparison": reused,
                "result": st.result, "error": None}


def payload(sess) -> dict:
    st = getattr(sess, "reprint", None)
    if st is None:
        return {
            "has_sample": False, "sample_size": None, "boxes": None,
            "nominals": None, "min_tol": None, "result": None, "error": None,
        }
    size = None
    if st.sample is not None:
        h, w = st.sample.shape
        size = [w, h]
    return {
        "has_sample": st.sample is not None,
        "sample_size": size,
        "boxes": [list(b) for b in st.boxes] if st.boxes else None,
        "nominals": list(st.nominals) if st.nominals else None,
        "min_tol": list(st.min_tol) if st.min_tol else None,
        "result": st.result,
        "error": st.error,
    }
