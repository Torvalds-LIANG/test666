/**
 * 多边形与几何工具（纯函数）。
 * 世界坐标系：+x 向右、+y 向上，角度逆时针为正；场地为 CCW 简单多边形。
 */

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function num(v, fallback = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

/** 有符号面积（CCW 为正）。 */
export function signedArea(poly) {
  if (!Array.isArray(poly) || poly.length < 3) return 0;
  let s = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    s += x0 * y1 - x1 * y0;
  }
  return 0.5 * s;
}

export function polygonArea(poly) {
  return Math.abs(signedArea(poly));
}

export function polygonPerimeter(poly) {
  if (!Array.isArray(poly) || poly.length < 2) return 0;
  let s = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    s += Math.hypot(x1 - x0, y1 - y0);
  }
  return s;
}

export function bounds(poly) {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const [x, y] of poly) {
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
  }
  return [x0, y0, x1, y1];
}

/** 面积加权质心；退化时退化为顶点平均。 */
export function centroid(poly) {
  if (!Array.isArray(poly) || poly.length === 0) return [0, 0];
  let a = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    const cross = x0 * y1 - x1 * y0;
    a += cross;
    cx += (x0 + x1) * cross;
    cy += (y0 + y1) * cross;
  }
  if (Math.abs(a) < 1e-12) {
    const n = poly.length;
    return [poly.reduce((s, p) => s + p[0], 0) / n, poly.reduce((s, p) => s + p[1], 0) / n];
  }
  a *= 0.5;
  return [cx / (6 * a), cy / (6 * a)];
}

/** 射线法判断点是否在多边形内（边界点结果不稳定，仅用于内部/外部判断）。 */
export function pointInPolygon(pt, poly) {
  const [x, y] = pt;
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y)) {
      const xin = xi + ((y - yi) * (xj - xi)) / (yj - yi);
      if (xin > x) inside = !inside;
    }
  }
  return inside;
}

export function distanceToSegment(px, py, ax, ay, bx, by) {
  const abx = bx - ax;
  const aby = by - ay;
  const denom = abx * abx + aby * aby;
  if (denom <= 1e-18) return Math.hypot(px - ax, py - ay);
  let t = ((px - ax) * abx + (py - ay) * aby) / denom;
  t = clamp(t, 0, 1);
  return Math.hypot(px - (ax + t * abx), py - (ay + t * aby));
}

/** 点到多边形边界的最短距离（无符号）。 */
export function distToBoundary(pt, poly) {
  if (!Array.isArray(poly) || poly.length < 2) return Infinity;
  let best = Infinity;
  for (let i = 0; i < poly.length; i += 1) {
    const [ax, ay] = poly[i];
    const [bx, by] = poly[(i + 1) % poly.length];
    const d = distanceToSegment(pt[0], pt[1], ax, ay, bx, by);
    if (d < best) best = d;
  }
  return best;
}

/** 带符号距离：多边形内部为正。 */
export function signedClearance(pt, poly) {
  if (!Array.isArray(poly) || poly.length < 3) return 0;
  const d = distToBoundary(pt, poly);
  return pointInPolygon(pt, poly) ? d : -d;
}

function orient(a, b, c) {
  const v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  if (Math.abs(v) < 1e-9) return 0;
  return v > 0 ? 1 : -1;
}

function onSegment(a, b, c) {
  return (
    Math.min(a[0], b[0]) - 1e-9 <= c[0] && c[0] <= Math.max(a[0], b[0]) + 1e-9 &&
    Math.min(a[1], b[1]) - 1e-9 <= c[1] && c[1] <= Math.max(a[1], b[1]) + 1e-9
  );
}

/** 线段相交（含共线重叠/端点接触），用于自交检测。 */
export function segmentsIntersect(a, b, c, d) {
  const o1 = orient(a, b, c);
  const o2 = orient(a, b, d);
  const o3 = orient(c, d, a);
  const o4 = orient(c, d, b);
  if (o1 !== o2 && o3 !== o4) return true;
  if (o1 === 0 && onSegment(a, b, c)) return true;
  if (o2 === 0 && onSegment(a, b, d)) return true;
  if (o3 === 0 && onSegment(c, d, a)) return true;
  if (o4 === 0 && onSegment(c, d, b)) return true;
  return false;
}

/**
 * 校验简单多边形：≥3 个顶点、无重复点、无边自交。
 * @returns {{ok: boolean, code: string, message: string}}
 */
export function validatePolygon(poly) {
  if (!Array.isArray(poly) || poly.length < 3) {
    return { ok: false, code: 'too_few', message: '至少需要 3 个顶点' };
  }
  for (let i = 0; i < poly.length; i += 1) {
    for (let j = i + 1; j < poly.length; j += 1) {
      if (Math.hypot(poly[i][0] - poly[j][0], poly[i][1] - poly[j][1]) < 1e-6) {
        return { ok: false, code: 'duplicate', message: `顶点 ${i + 1} 与 ${j + 1} 重合` };
      }
    }
  }
  if (polygonArea(poly) < 1e-6) {
    return { ok: false, code: 'zero_area', message: '多边形面积为 0' };
  }
  const n = poly.length;
  for (let i = 0; i < n; i += 1) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    for (let j = i + 1; j < n; j += 1) {
      if (j === i || (j + 1) % n === i || (i + 1) % n === j) continue;
      const c = poly[j];
      const d = poly[(j + 1) % n];
      if (segmentsIntersect(a, b, c, d)) {
        return {
          ok: false,
          code: 'self_intersect',
          message: `边 ${i + 1}-${i + 2} 与边 ${j + 1}-${j + 2} 相交（多边形自交）`,
        };
      }
    }
  }
  return { ok: true, code: 'ok', message: '简单多边形 ✓' };
}

/** 最大内切圆半径近似（Chebyshev 中心，网格 + 局部细化）。 */
export function polygonInradius(poly) {
  if (!Array.isArray(poly) || poly.length < 3) return 0;
  const [x0, y0, x1, y1] = bounds(poly);
  const w = x1 - x0;
  const h = y1 - y0;
  if (w <= 0 || h <= 0) return 0;
  let best = { r: -Infinity, x: (x0 + x1) / 2, y: (y0 + y1) / 2 };
  const N = 20;
  for (let i = 0; i <= N; i += 1) {
    for (let j = 0; j <= N; j += 1) {
      const x = x0 + (i / N) * w;
      const y = y0 + (j / N) * h;
      if (!pointInPolygon([x, y], poly)) continue;
      const r = distToBoundary([x, y], poly);
      if (r > best.r) best = { r, x, y };
    }
  }
  if (!Number.isFinite(best.r)) return 0;
  let step = Math.max(w, h) / N;
  for (let iter = 0; iter < 5; iter += 1) {
    step *= 0.5;
    let improved = false;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      const x = best.x + dx * step;
      const y = best.y + dy * step;
      if (!pointInPolygon([x, y], poly)) continue;
      const r = distToBoundary([x, y], poly);
      if (r > best.r + 1e-9) {
        best = { r, x, y };
        improved = true;
      }
    }
    if (!improved && iter > 2) break;
  }
  return Math.max(0, best.r);
}

/** 网格吸附。step<=0 时不吸附。 */
export function snapValue(v, step) {
  if (!step || step <= 0) return v;
  return Math.round(v / step) * step;
}

export function projectPointOnSegment(px, py, ax, ay, bx, by) {
  const abx = bx - ax;
  const aby = by - ay;
  const denom = abx * abx + aby * aby;
  if (denom <= 1e-18) return [ax, ay];
  const t = clamp(((px - ax) * abx + (py - ay) * aby) / denom, 0, 1);
  return [ax + t * abx, ay + t * aby];
}

/** 距给定点最近的边：返回 {index, point, dist}。 */
export function nearestEdge(poly, pt) {
  if (!Array.isArray(poly) || poly.length < 2) return null;
  let best = null;
  for (let i = 0; i < poly.length; i += 1) {
    const [ax, ay] = poly[i];
    const [bx, by] = poly[(i + 1) % poly.length];
    const [px, py] = projectPointOnSegment(pt[0], pt[1], ax, ay, bx, by);
    const d = Math.hypot(pt[0] - px, pt[1] - py);
    if (!best || d < best.dist) best = { index: i, point: [px, py], dist: d };
  }
  return best;
}

/** 保证 CCW（就地返回新数组）。 */
export function ensureCCW(poly) {
  return signedArea(poly) < 0 ? poly.slice().reverse() : poly.slice();
}

/**
 * 多边形向内偏移 d 米（仅用于可视化危险带，非精确几何内核）。
 * 对 CCW 多边形：每条边向内部（左侧）平移 d，再求相邻边交点。
 * 尖角限制 miter 长度，失败时退化为边端点。
 */
export function offsetPolygonInward(poly, d) {
  const n = poly.length;
  if (n < 3 || d <= 0) return poly.map((p) => [...p]);
  const lines = [];
  for (let i = 0; i < n; i += 1) {
    const [ax, ay] = poly[i];
    const [bx, by] = poly[(i + 1) % n];
    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.hypot(dx, dy) || 1e-9;
    // CCW 多边形内部在边左侧：左法线 (-dy, dx)
    lines.push({
      px: ax + (-dy / len) * d,
      py: ay + (dx / len) * d,
      dx: dx / len,
      dy: dy / len,
    });
  }
  const out = [];
  for (let i = 0; i < n; i += 1) {
    const prev = lines[(i - 1 + n) % n];
    const cur = lines[i];
    const cross = prev.dx * cur.dy - prev.dy * cur.dx;
    if (Math.abs(cross) < 1e-9) {
      out.push([cur.px, cur.py]);
      continue;
    }
    const rx = cur.px - prev.px;
    const ry = cur.py - prev.py;
    const t = (rx * cur.dy - ry * cur.dx) / cross;
    const px = prev.px + prev.dx * t;
    const py = prev.py + prev.dy * t;
    if (!Number.isFinite(px) || !Number.isFinite(py) || Math.hypot(px - poly[i][0], py - poly[i][1]) > d * 8) {
      out.push([cur.px, cur.py]);
    } else {
      out.push([px, py]);
    }
  }
  return out;
}

export function formatNumber(v, digits = 2, fallback = '—') {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return n.toFixed(digits);
}
