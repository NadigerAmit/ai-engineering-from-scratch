// Small SVG kit for the matrix-guide figures: 640-unit width, course tokens,
// coordinate plots, and the legibility checks from the blueprint-figure skill.
import { writeFileSync } from 'node:fs';

export const tok = (name, hex) => `var(--m-${name}, ${hex})`;
export const INK = tok('ink', '#1a1a1a');
export const SOFT = tok('ink-soft', '#4a4a4a');
export const MUTE = tok('ink-mute', '#6f6f6a');
export const PANEL = tok('panel', '#f3f1e8');
export const EDGE = tok('panel-edge', '#e4e1d4');

const HUES = {
  grey: ['#5e5e59', '#ecebe3'],
  blue: ['#2f5d9a', '#e6edf6'],
  teal: ['#18696a', '#e1efee'],
  violet: ['#5b4fa3', '#ebe8f5'],
  green: ['#336b40', '#e5f0e4'],
  amber: ['#85590c', '#f5ecd9'],
  plum: ['#8a3d72', '#f4e6ef'],
  olive: ['#515f26', '#eef0dc'],
  indigo: ['#4b4f9e', '#e9e9f6'],
  rose: ['#b0344d', '#f7e4e7'],
};
export const ink = (h) => tok(`${h}-ink`, HUES[h][0]);
export const fill = (h) => tok(`${h}-fill`, HUES[h][1]);

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const f = (n) => (Math.round(n * 100) / 100).toString();

export class Fig {
  constructor(id, title, desc, height) {
    this.id = id;
    this.title = title;
    this.desc = desc;
    this.H = height;
    this.els = [];
    this.texts = [];
    this.segs = [];
    this.order = 0;
    this.errors = [];
    this.push(`<rect x="10" y="10" width="620" height="${height - 20}" rx="8" fill="${PANEL}" stroke="${EDGE}"/>`);
  }

  push(s) {
    this.els.push(s);
    return this.order++;
  }

  addSeg(x1, y1, x2, y2, order) {
    this.segs.push({ x1, y1, x2, y2, order });
  }

  line(x1, y1, x2, y2, o = {}) {
    const order = this.push(
      `<line x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}" stroke="${o.stroke ?? INK}" stroke-width="${o.w ?? 1.2}"` +
        `${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}${o.round ? ' stroke-linecap="round"' : ''}${o.opacity ? ` stroke-opacity="${o.opacity}"` : ''}/>`,
    );
    if (!o.noCheck) this.addSeg(x1, y1, x2, y2, order);
  }

  poly(pts, o = {}) {
    const close = o.close ?? true;
    const tag = close ? 'polygon' : 'polyline';
    const order = this.push(
      `<${tag} points="${pts.map((p) => `${f(p[0])},${f(p[1])}`).join(' ')}" fill="${o.fill ?? 'none'}" stroke="${o.stroke ?? 'none'}"` +
        `${o.stroke ? ` stroke-width="${o.w ?? 1.2}" stroke-linejoin="round"` : ''}${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}` +
        `${o.opacity ? ` fill-opacity="${o.opacity}"` : ''}/>`,
    );
    if (o.stroke && !o.noCheck) {
      const n = pts.length;
      for (let i = 0; i < (close ? n : n - 1); i++) {
        const a = pts[i];
        const b = pts[(i + 1) % n];
        this.addSeg(a[0], a[1], b[0], b[1], order);
      }
    }
  }

  circle(cx, cy, r, o = {}) {
    const order = this.push(
      `<circle cx="${f(cx)}" cy="${f(cy)}" r="${r}" fill="${o.fill ?? INK}"${o.stroke ? ` stroke="${o.stroke}" stroke-width="${o.w ?? 1.2}"` : ''}${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}${o.opacity ? ` fill-opacity="${o.opacity}"` : ''}/>`,
    );
    return order;
  }

  arrow(x1, y1, x2, y2, o = {}) {
    const w = o.w ?? 2.2;
    const head = o.head ?? 9;
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const stroke = o.stroke ?? INK;
    const bx = x2 - head * 0.8 * Math.cos(ang);
    const by = y2 - head * 0.8 * Math.sin(ang);
    this.line(x1, y1, bx, by, { stroke, w, dash: o.dash, noCheck: o.noCheck });
    const hw = head * 0.42;
    const px = -Math.sin(ang);
    const py = Math.cos(ang);
    const order = this.push(
      `<polygon points="${f(x2)},${f(y2)} ${f(x2 - head * Math.cos(ang) + hw * px)},${f(y2 - head * Math.sin(ang) + hw * py)} ${f(x2 - head * Math.cos(ang) - hw * px)},${f(y2 - head * Math.sin(ang) - hw * py)}" fill="${stroke}"/>`,
    );
    if (!o.noCheck) this.addSeg(bx, by, x2, y2, order);
  }

  // Text. anchor: start | middle | end. knock draws a panel-coloured patch behind it.
  text(x, y, s, o = {}) {
    const size = o.size ?? 11;
    const anchor = o.anchor ?? 'start';
    if (size < 11) this.errors.push(`font below 11: ${s}`);
    if (/…|\.\.\./.test(s)) this.errors.push(`ellipsis in label: ${s}`);
    const w = s.length * size * 0.6 + (o.spacing ? s.length * o.spacing : 0);
    const x0 = anchor === 'start' ? x : anchor === 'middle' ? x - w / 2 : x - w;
    const box = { x0, x1: x0 + w, y0: y - 0.78 * size, y1: y + 0.22 * size, s };
    if (box.x0 < 1 || box.x1 > 639 || box.y0 < 1 || box.y1 > this.H - 1) this.errors.push(`text outside figure: ${s}`);
    let knockOrder = -1;
    if (o.knock) {
      knockOrder = this.push(`<rect class="m-knock" x="${f(box.x0 - 2)}" y="${f(box.y0 - 1)}" width="${f(w + 4)}" height="${f(size * 1.0 + 2)}" fill="${o.knockFill ?? PANEL}"/>`);
    }
    this.push(
      `<text x="${f(x)}" y="${f(y)}" font-size="${size}"${o.weight ? ` font-weight="${o.weight}"` : ''}${anchor !== 'start' ? ` text-anchor="${anchor}"` : ''}` +
        `${o.spacing ? ` letter-spacing="${o.spacing}"` : ''} fill="${o.fill ?? INK}">${esc(s)}</text>`,
    );
    this.texts.push({ ...box, knockOrder });
  }

  kicker(x, y, s) {
    this.text(x, y, s.toUpperCase(), { fill: MUTE, spacing: 1.2 });
  }

  check() {
    const T = this.texts;
    for (let i = 0; i < T.length; i++) {
      for (let j = i + 1; j < T.length; j++) {
        const a = T[i];
        const b = T[j];
        const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
        const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
        if (ox > 0.5 && oy > 0.5) this.errors.push(`text overlap: "${a.s}" / "${b.s}"`);
      }
    }
    for (const t of T) {
      const r = { x0: t.x0 + 1.5, x1: t.x1 - 1.5, y0: t.y0 + 1.5, y1: t.y1 - 1.5 };
      for (const g of this.segs) {
        if (g.order < t.knockOrder) continue;
        if (segHitsBox(g, r)) {
          this.errors.push(`line crosses text: "${t.s}"`);
          break;
        }
      }
    }
  }

  svg() {
    this.check();
    const body = this.els.map((e) => `  ${e}`).join('\n');
    const out =
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 ${this.H}" role="img" aria-labelledby="${this.id}-title ${this.id}-desc" font-family="JetBrains Mono, ui-monospace, monospace" fill="${INK}">\n` +
      `  <title id="${this.id}-title">${esc(this.title)}</title>\n  <desc id="${this.id}-desc">${esc(this.desc)}</desc>\n${body}\n</svg>\n`;
    if (out.length > 40000) this.errors.push(`file too large: ${out.length}`);
    if (this.desc.length < 40) this.errors.push('desc too short');
    return out;
  }
}

function segHitsBox(g, r) {
  let t0 = 0;
  let t1 = 1;
  const dx = g.x2 - g.x1;
  const dy = g.y2 - g.y1;
  const p = [-dx, dx, -dy, dy];
  const q = [g.x1 - r.x0, r.x1 - g.x1, g.y1 - r.y0, r.y1 - g.y1];
  for (let i = 0; i < 4; i++) {
    if (p[i] === 0) {
      if (q[i] < 0) return false;
    } else {
      const t = q[i] / p[i];
      if (p[i] < 0) {
        if (t > t1) return false;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return false;
        if (t < t1) t1 = t;
      }
    }
  }
  return t0 <= t1;
}

// Coordinate plot with equal x/y scale. Data coordinates are y-up.
export class Plot {
  constructor(fig, { x, y, w, h, xr, yr, grid = 1, ticks = grid, frame = true, tickFmt = (v) => String(v) }) {
    this.fig = fig;
    const s = Math.min(w / (xr[1] - xr[0]), h / (yr[1] - yr[0]));
    this.s = s;
    const pw = s * (xr[1] - xr[0]);
    const ph = s * (yr[1] - yr[0]);
    this.x0 = x + (w - pw) / 2;
    this.y0 = y + (h - ph) / 2;
    this.pw = pw;
    this.ph = ph;
    this.xr = xr;
    this.yr = yr;
    if (frame) fig.poly([[this.x0, this.y0], [this.x0 + pw, this.y0], [this.x0 + pw, this.y0 + ph], [this.x0, this.y0 + ph]], { stroke: EDGE, w: 1, noCheck: true });
    if (grid) {
      for (let v = Math.ceil(xr[0] / grid) * grid; v <= xr[1] + 1e-9; v += grid) {
        if (Math.abs(v) < 1e-9) continue;
        fig.line(this.X(v), this.y0, this.X(v), this.y0 + ph, { stroke: EDGE, w: 1, noCheck: true });
      }
      for (let v = Math.ceil(yr[0] / grid) * grid; v <= yr[1] + 1e-9; v += grid) {
        if (Math.abs(v) < 1e-9) continue;
        fig.line(this.x0, this.Y(v), this.x0 + pw, this.Y(v), { stroke: EDGE, w: 1, noCheck: true });
      }
    }
    // axes through the origin
    if (xr[0] <= 0 && xr[1] >= 0) fig.line(this.X(0), this.y0, this.X(0), this.y0 + ph, { stroke: MUTE, w: 1.2, noCheck: true });
    if (yr[0] <= 0 && yr[1] >= 0) fig.line(this.x0, this.Y(0), this.x0 + pw, this.Y(0), { stroke: MUTE, w: 1.2, noCheck: true });
    if (ticks) {
      for (let v = Math.ceil(xr[0] / ticks) * ticks; v <= xr[1] + 1e-9; v += ticks) {
        fig.text(this.X(v), this.y0 + ph + 16, tickFmt(v), { anchor: 'middle', fill: MUTE });
      }
      for (let v = Math.ceil(yr[0] / ticks) * ticks; v <= yr[1] + 1e-9; v += ticks) {
        fig.text(this.x0 - 4, this.Y(v) + 4, tickFmt(v), { anchor: 'end', fill: MUTE });
      }
    }
  }

  X(v) {
    return this.x0 + this.s * (v - this.xr[0]);
  }

  Y(v) {
    return this.y0 + this.ph - this.s * (v - this.yr[0]);
  }

  P(p) {
    return [this.X(p[0]), this.Y(p[1])];
  }

  line(a, b, o) {
    const A = this.P(a);
    const B = this.P(b);
    this.fig.line(A[0], A[1], B[0], B[1], o);
  }

  arrow(a, b, o) {
    const A = this.P(a);
    const B = this.P(b);
    this.fig.arrow(A[0], A[1], B[0], B[1], o);
  }

  poly(pts, o) {
    this.fig.poly(pts.map((p) => this.P(p)), o);
  }

  dot(p, o = {}) {
    const A = this.P(p);
    this.fig.circle(A[0], A[1], o.r ?? 3.5, { fill: o.fill ?? INK, stroke: o.stroke, opacity: o.opacity });
  }

  // label anchored at the data point plus a pixel offset
  label(p, dx, dy, s, o = {}) {
    const A = this.P(p);
    this.fig.text(A[0] + dx, A[1] + dy, s, o);
  }

  // right-angle marker at p between unit directions u and v (data coordinates)
  rightAngle(p, u, v, size = 9, o = {}) {
    const A = this.P(p);
    const ux = u[0] * size;
    const uy = -u[1] * size;
    const vx = v[0] * size;
    const vy = -v[1] * size;
    this.fig.poly(
      [[A[0] + ux, A[1] + uy], [A[0] + ux + vx, A[1] + uy + vy], [A[0] + vx, A[1] + vy]],
      { stroke: o.stroke ?? INK, w: 1.2, close: false, noCheck: true },
    );
  }

  // arc around the origin from angle a1 to a2 (radians, data space), with an arrowhead
  arc(centre, radius, a1, a2, o = {}) {
    const C = this.P(centre);
    const n = 14;
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const a = a1 + ((a2 - a1) * i) / n;
      pts.push([C[0] + radius * Math.cos(a), C[1] - radius * Math.sin(a)]);
    }
    const last = pts[n];
    const prev = pts[n - 2];
    this.fig.poly(pts.slice(0, n - 1), { stroke: o.stroke ?? INK, w: 1.4, close: false, noCheck: true });
    this.fig.arrow(prev[0], prev[1], last[0], last[1], { stroke: o.stroke ?? INK, w: 1.4, head: 7, noCheck: true });
  }
}

export const mul = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
export const det2 = (M) => M[0][0] * M[1][1] - M[0][1] * M[1][0];
export const matmul = (A, B) => [
  [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
  [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
];
export const transpose = (M) => [[M[0][0], M[1][0]], [M[0][1], M[1][1]]];
export const circlePts = (M = [[1, 0], [0, 1]], n = 72, r = 1) =>
  Array.from({ length: n }, (_, i) => mul(M, [r * Math.cos((2 * Math.PI * i) / n), r * Math.sin((2 * Math.PI * i) / n)]));

// Eigen-decomposition of a symmetric 2x2: returns [{val, vec}] sorted by value, descending.
export function eigSym([[a, b], [, d]]) {
  const m = (a + d) / 2;
  const r = Math.hypot((a - d) / 2, b);
  const th = 0.5 * Math.atan2(2 * b, a - d);
  return [
    { val: m + r, vec: [Math.cos(th), Math.sin(th)] },
    { val: m - r, vec: [-Math.sin(th), Math.cos(th)] },
  ];
}

// SVD of a 2x2 matrix: A = U diag(s) V^T. Returns {U, s, V} with columns as vectors.
export function svd2(A) {
  const AtA = matmul(transpose(A), A);
  const [e1, e2] = eigSym(AtA);
  const s = [Math.sqrt(e1.val), Math.sqrt(Math.max(e2.val, 0))];
  const u1 = mul(A, e1.vec).map((x) => x / s[0]);
  const u2 = [-u1[1], u1[0]];
  const dot = u2[0] * mul(A, e2.vec)[0] + u2[1] * mul(A, e2.vec)[1];
  return { s, v: [e1.vec, e2.vec], u: [u1, dot >= 0 ? u2 : [-u2[0], -u2[1]]] };
}

export function write(fig, path) {
  const svg = fig.svg();
  writeFileSync(path, svg);
  if (fig.errors.length) {
    console.error(`${fig.id}: ${fig.errors.length} finding(s)`);
    for (const e of fig.errors) console.error(`  - ${e}`);
    process.exitCode = 1;
  } else {
    console.log(`${fig.id}: ok (${svg.length} bytes, ${fig.els.length} elements)`);
  }
}
