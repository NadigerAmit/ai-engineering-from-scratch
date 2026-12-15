// Figures for the advanced sections of the matrix guide.
import { Fig, Plot, INK, SOFT, MUTE, EDGE, ink, fill, mul, det2, matmul, transpose, circlePts, eigSym, svd2, write } from './kit.mjs';

const OUT = new URL('../', import.meta.url).pathname;
const r2 = (v) => (Math.round(v * 100) / 100).toFixed(2);

// ---------------------------------------------------------------- 7. rank 2: column space is a plane (3D)
{
  const fig = new Fig(
    'fig-mg-column-space-3d',
    'A rank 2 matrix in 3D sends all inputs onto a plane and sends one direction to zero',
    'Oblique 3D drawing with axes x, y, z. The matrix A has columns col1 = (1,2,1), col2 = (2,4,0) and col3 = (3,6,1) = col1 + col2. All outputs A x lie on the plane spanned by col1 and col2, so the rank is 2. The null vector n = (1,1,-1) satisfies A n = 0: the whole line along n is squeezed to the origin.',
    380,
  );
  fig.kicker(30, 34, 'Column space of A = [[1,2,3],[2,4,6],[1,0,1]]');
  const s = 58;
  const ox = 110;
  const oy = 215;
  const ex = [-0.5, -0.3];
  const ey = [0.95, 0.2];
  const ez = [0, 1];
  const P = (v) => [ox + s * (v[0] * ex[0] + v[1] * ey[0] + v[2] * ez[0]), oy - s * (v[0] * ex[1] + v[1] * ey[1] + v[2] * ez[1])];
  const c1 = [1, 2, 1];
  const c2 = [2, 4, 0];
  const c3 = [3, 6, 1];
  const n = [1, 1, -1];
  const axis = (v, name, dx, dy) => {
    const a = P([0, 0, 0]);
    const b = P(v);
    fig.line(a[0], a[1], b[0], b[1], { stroke: MUTE, w: 1.2, noCheck: true });
    fig.text(b[0] + dx, b[1] + dy, name, { fill: MUTE });
  };
  axis([2.6, 0, 0], 'x', -14, 12);
  axis([0, 6.2, 0], 'y', 6, 4);
  axis([0, 0, 2.5], 'z', 6, 4);
  const O = P([0, 0, 0]);
  fig.poly([O, P(c1), P(c3), P(c2)], { fill: fill('violet'), stroke: ink('violet'), w: 1.2, dash: '5 4', opacity: 0.8 });
  const t1 = P(c1);
  const t2 = P(c2);
  const t3 = P(c3);
  const tn = P(n);
  fig.arrow(O[0], O[1], t1[0], t1[1], { stroke: ink('violet'), w: 2.6 });
  fig.arrow(O[0], O[1], t2[0], t2[1], { stroke: ink('violet'), w: 2.6 });
  fig.arrow(O[0], O[1], t3[0], t3[1], { stroke: ink('green'), w: 2.2, dash: '6 4' });
  fig.arrow(O[0], O[1], tn[0], tn[1], { stroke: ink('rose'), w: 2.6 });
  fig.text(t1[0] + 4, t1[1] - 10, 'col1 = (1,2,1)', { fill: ink('violet'), weight: 700 });
  fig.text(t2[0] + 4, t2[1] + 18, 'col2 = (2,4,0)', { fill: ink('violet'), weight: 700, knock: true });
  fig.text(t3[0] + 8, t3[1] - 10, 'col3 = col1 + col2 = (3,6,1)', { fill: ink('green'), weight: 700 });
  fig.text(tn[0] + 8, tn[1] + 2, 'null vector n = (1,1,-1)', { fill: ink('rose'), weight: 700 });
  fig.text(tn[0] + 8, tn[1] + 19, 'A n = 0: squeezed to the origin', { fill: ink('rose') });
  fig.text(30, 333, 'rank = 2: outputs fill only the violet plane. nullity = 3 - 2 = 1, so det A = 0.', { weight: 700 });
  fig.text(30, 350, 'x points toward the viewer (oblique view). Dashed green: col3 is a mix of col1 and col2.', { fill: SOFT });
  fig.text(30, 367, 'A cannot be inverted: many inputs share one output, and most outputs are unreachable.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-column-space-3d.svg`);
}

// ---------------------------------------------------------------- 8. eigenvectors
{
  const A = [[2, 1], [1, 2]];
  const [e1, e2] = eigSym(A);
  const fig = new Fig(
    'fig-mg-eigen-ellipse',
    'Eigenvectors are the directions A only stretches, and they are the axes of the image ellipse',
    'Left: the unit circle with eigenvectors v1 = (1,1)/sqrt2 and v2 = (1,-1)/sqrt2 of A = [[2,1],[1,2]], and an ordinary vector u = (1,0). Right: A maps the circle to an ellipse whose axes lie along v1 and v2 with lengths 3 and 1. A v1 = 3 v1 and A v2 = v2, but A u = (2,1) points in a new direction.',
    395,
  );
  const opt = { y: 46, w: 280, h: 250, xr: [-3.5, 3.5], yr: [-3.5, 3.5] };
  fig.kicker(30, 34, 'Before: unit circle');
  fig.kicker(340, 34, 'After: ellipse A x');
  const L = new Plot(fig, { x: 30, ...opt });
  const R = new Plot(fig, { x: 340, ...opt });
  L.poly(circlePts(), { fill: fill('blue'), stroke: ink('blue'), w: 1.4, opacity: 0.6 });
  L.line([-2.9 * e1.vec[0], -2.9 * e1.vec[1]], [2.9 * e1.vec[0], 2.9 * e1.vec[1]], { stroke: ink('olive'), w: 1, dash: '5 4' });
  L.line([-2.9 * e2.vec[0], -2.9 * e2.vec[1]], [2.9 * e2.vec[0], 2.9 * e2.vec[1]], { stroke: ink('olive'), w: 1, dash: '5 4' });
  L.arrow([0, 0], e1.vec, { stroke: ink('olive'), w: 2.6, head: 8 });
  L.arrow([0, 0], e2.vec, { stroke: ink('olive'), w: 2.6, head: 8 });
  L.arrow([0, 0], [1, 0], { stroke: ink('blue'), w: 2.2, head: 8 });
  L.label(e1.vec, 8, -4, 'v1', { fill: ink('olive'), weight: 700, knock: true });
  L.label(e2.vec, -8, -4, 'v2', { fill: ink('olive'), weight: 700, anchor: 'end', knock: true });
  L.label([1, 0], 6, 14, 'u', { fill: ink('blue'), weight: 700 });
  R.poly(circlePts(), { stroke: ink('blue'), w: 1, dash: '4 3' });
  R.poly(circlePts(A), { fill: fill('violet'), stroke: ink('violet'), w: 1.6, opacity: 0.8 });
  R.arrow([0, 0], [3 * e1.vec[0], 3 * e1.vec[1]], { stroke: ink('green'), w: 2.6, head: 8 });
  R.arrow([0, 0], e2.vec, { stroke: ink('green'), w: 2.6, head: 8 });
  R.arrow([0, 0], mul(A, [1, 0]), { stroke: ink('violet'), w: 2, head: 8 });
  R.label([3 * e1.vec[0], 3 * e1.vec[1]], 6, -6, 'A v1 = 3 v1', { fill: ink('green'), weight: 700 });
  R.label(e2.vec, -10, -22, 'A v2 = v2', { fill: ink('green'), weight: 700, anchor: 'end', knock: true });
  const t2 = R.P(e2.vec);
  fig.line(t2[0] - 8, t2[1] - 19, t2[0] - 2, t2[1] - 4, { stroke: ink('green'), w: 1, noCheck: true });
  R.label([2, 1], 8, 12, 'A u = (2,1)', { fill: ink('violet'), weight: 700, knock: true });
  fig.text(30, 332, 'det A = 3 x 1 = 3: the product of the eigenvalues. trace A = 3 + 1 = 4.', { weight: 700 });
  fig.text(30, 349, 'Olive: eigenvectors. Green: eigenvectors after A (same line, new length).', { fill: SOFT });
  fig.text(30, 366, 'Violet: image of the circle. Dashed blue: the original circle. u turns; v1 and v2 do not.', { fill: SOFT });
  fig.text(30, 383, 'A symmetric matrix has perpendicular eigenvectors: the ellipse axes.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-eigen-ellipse.svg`);
}

// ---------------------------------------------------------------- 9. stability of repeated multiplication
{
  const th = Math.PI / 6;
  const rot = [[Math.cos(th), -Math.sin(th)], [Math.sin(th), Math.cos(th)]];
  const cases = [
    { r: 0.9, t: '|lambda| = 0.9', note: 'shrinks to 0', hue: 'green' },
    { r: 1.0, t: '|lambda| = 1.0', note: 'keeps its size', hue: 'blue' },
    { r: 1.1, t: '|lambda| = 1.1', note: 'grows without bound', hue: 'rose' },
  ];
  const fig = new Fig(
    'fig-mg-stability',
    'Repeated multiplication by W shrinks, keeps, or grows a vector depending on |lambda|',
    'Three plots show h(k+1) = W h(k) for W = r times a 30 degree rotation, starting at (2,0) and running 12 steps. With r = 0.9 the points spiral in toward the origin. With r = 1.0 they stay on a circle of radius 2. With r = 1.1 they spiral out to a radius of about 6.3. The eigenvalues of W have magnitude r.',
    355,
  );
  cases.forEach((c, i) => {
    const x = 25 + i * 200;
    fig.kicker(x + 4, 34, c.t);
    const P = new Plot(fig, { x, y: 46, w: 190, h: 190, xr: [-7, 7], yr: [-7, 7], grid: 5, ticks: 5 });
    const W = [[c.r * rot[0][0], c.r * rot[0][1]], [c.r * rot[1][0], c.r * rot[1][1]]];
    let h = [2, 0];
    const pts = [h];
    for (let k = 0; k < 12; k++) {
      h = mul(W, h);
      pts.push(h);
    }
    P.poly(pts, { stroke: ink(c.hue), w: 1.4, close: false });
    pts.forEach((p, k) => P.dot(p, { r: k === 0 ? 4 : 2.6, fill: ink(c.hue) }));
    P.label(pts[0], 6, 14, 'k = 0', { fill: INK, knock: true });
    const e = pts[12];
    if (c.r === 1.0) P.label(pts[0], 6, 28, 'and k = 12', { fill: SOFT, knock: true });
    else P.label(e, c.r > 1 ? -6 : 6, -10, 'k = 12', { fill: ink(c.hue), weight: 700, anchor: c.r > 1 ? 'end' : 'start', knock: true });
    fig.text(x + 4, 276, `W = ${c.r.toFixed(1)} R(30)`, { weight: 700 });
    fig.text(x + 4, 293, `${c.note}`, { fill: ink(c.hue), weight: 700 });
    fig.text(x + 4, 310, `|h(12)| = ${r2(Math.hypot(e[0], e[1]))}`, { fill: SOFT });
  });
  fig.text(25, 337, 'Backpropagation multiplies by W at every step, so |lambda| decides explode or vanish.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-stability.svg`);
}

// ---------------------------------------------------------------- 10. SVD: rotate, stretch, rotate
{
  const A = [[3, 0], [4, 5]];
  const { s, v, u } = svd2(A);
  const V = [[v[0][0], v[1][0]], [v[0][1], v[1][1]]];
  const Vt = transpose(V);
  const S = [[s[0], 0], [0, s[1]]];
  const U = [[u[0][0], u[1][0]], [u[0][1], u[1][1]]];
  const p0 = [1, 0];
  const p1 = mul(Vt, p0);
  const p2 = mul(S, p1);
  const p3 = mul(U, p2);
  const fig = new Fig(
    'fig-mg-svd-steps',
    'Any matrix is a rotation, then an axis stretch, then another rotation',
    `Four plots follow the unit circle through A = [[3,0],[4,5]] = U S V^T. Step 1: the circle with right singular vectors v1 and v2. Step 2: V^T rotates so v1 and v2 lie on the x and y axes. Step 3: S stretches x by sigma1 = ${r2(s[0])} and y by sigma2 = ${r2(s[1])}. Step 4: U rotates the ellipse into its final position. The tracked point p moves from (1,0) to (3,4).`,
    650,
  );
  const stages = [
    { k: '1 Input circle, axes v1 v2', M: [[1, 0], [0, 1]], arrows: [[v[0], 'v1'], [v[1], 'v2']], p: p0 },
    { k: '2 After V^T: axes aligned', M: Vt, arrows: [[[1, 0], 'e1'], [[0, 1], 'e2']], p: p1 },
    { k: '3 After S: stretched', M: matmul(S, Vt), arrows: [[[s[0], 0], 's1 e1'], [[0, s[1]], 's2 e2']], p: p2 },
    { k: '4 After U: A x circle', M: A, arrows: [[[s[0] * u[0][0], s[0] * u[0][1]], 's1 u1'], [[s[1] * u[1][0], s[1] * u[1][1]], 's2 u2']], p: p3 },
  ];
  stages.forEach((st, i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const x = 40 + col * 300;
    const top = 28 + row * 285;
    fig.kicker(x - 10, top + 6, st.k);
    const P = new Plot(fig, { x, y: top + 14, w: 240, h: 240, xr: [-7, 7], yr: [-7, 7], grid: 5, ticks: 5 });
    P.poly(circlePts(), { stroke: ink('blue'), w: 1, dash: '3 3' });
    P.poly(circlePts(st.M), { fill: fill(i < 1 ? 'blue' : 'violet'), stroke: ink(i < 1 ? 'blue' : 'violet'), w: 1.6, opacity: 0.7 });
    st.arrows.forEach(([a, name]) => {
      P.arrow([0, 0], a, { stroke: ink('olive'), w: 2.4, head: 7 });
    });
    P.dot(st.p, { r: 4, fill: ink('plum') });
    st.arrows.forEach(([a, name], j) => {
      const len = Math.hypot(a[0], a[1]);
      const bx = a[0] + (a[0] / len) * 0.2;
      const by = a[1] + (a[1] / len) * 0.2;
      P.label([bx, by], j === 0 ? 5 : -5, -5, name, { fill: ink('olive'), weight: 700, anchor: j === 0 ? 'start' : 'end', knock: true });
    });
    P.label(st.p, 8, 16, `p = (${r2(st.p[0])},${r2(st.p[1])})`, { fill: ink('plum'), weight: 700, knock: true });
  });
  fig.text(30, 612, `sigma1 = ${r2(s[0])}, sigma2 = ${r2(s[1])}: |det A| = sigma1 x sigma2 = ${r2(s[0] * s[1])} = 15.`, { weight: 700 });
  fig.text(30, 629, 'Olive arrows: singular vectors. Plum dot: one tracked point. Dashed blue: the unit circle.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-svd-steps.svg`);
}

// ---------------------------------------------------------------- 11. PCA
{
  let seed = 7;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const L = [[Math.sqrt(3), 0], [2 / Math.sqrt(3), Math.sqrt(2 - 4 / 3)]];
  const N = 80;
  let X = Array.from({ length: N }, () => mul(L, [gauss(), gauss()]));
  const mean = [X.reduce((a, p) => a + p[0], 0) / N, X.reduce((a, p) => a + p[1], 0) / N];
  X = X.map((p) => [p[0] - mean[0], p[1] - mean[1]]);
  const cxx = X.reduce((a, p) => a + p[0] * p[0], 0) / (N - 1);
  const cxy = X.reduce((a, p) => a + p[0] * p[1], 0) / (N - 1);
  const cyy = X.reduce((a, p) => a + p[1] * p[1], 0) / (N - 1);
  const [e1, e2] = eigSym([[cxx, cxy], [cxy, cyy]]);
  if (e1.vec[0] < 0) e1.vec = e1.vec.map((x) => -x);
  const ratio = e1.val / (e1.val + e2.val);
  console.log(`pca: cov=[[${r2(cxx)},${r2(cxy)}],[${r2(cxy)},${r2(cyy)}]] lambda=${r2(e1.val)},${r2(e2.val)} ratio=${r2(ratio)}`);
  const fig = new Fig(
    'fig-mg-pca',
    'PCA finds the direction of largest spread and projects the data onto it',
    `Left: 80 correlated points with their centre at the origin and two principal axes. PC1 points along the long direction with variance ${r2(e1.val)}, PC2 is perpendicular with variance ${r2(e2.val)}. Right: each point is projected straight onto the PC1 line, which keeps ${Math.round(ratio * 100)} percent of the variance.`,
    395,
  );
  const opt = { y: 46, w: 250, h: 250, xr: [-6, 6], yr: [-6, 6], grid: 2, ticks: 2 };
  fig.kicker(30, 34, 'Centred data and the axes');
  fig.kicker(340, 34, 'Project onto PC1');
  const Lp = new Plot(fig, { x: 45, ...opt });
  const Rp = new Plot(fig, { x: 355, ...opt });
  X.forEach((p) => Lp.dot(p, { r: 2.2, fill: ink('plum'), opacity: 0.65 }));
  const k = 2;
  const a1 = e1.vec.map((x) => x * k * Math.sqrt(e1.val));
  const a2 = e2.vec.map((x) => x * k * Math.sqrt(e2.val));
  Lp.arrow([-a1[0], -a1[1]], a1, { stroke: ink('green'), w: 2.6, head: 8 });
  Lp.arrow([-a2[0], -a2[1]], a2, { stroke: ink('olive'), w: 2.6, head: 8 });
  Lp.label(a1, 6, 4, 'PC1', { fill: ink('green'), weight: 700, knock: true });
  Lp.label(a2, -6, -6, 'PC2', { fill: ink('olive'), weight: 700, anchor: 'end', knock: true });
  X.forEach((p, i) => {
    const t = p[0] * e1.vec[0] + p[1] * e1.vec[1];
    const q = [t * e1.vec[0], t * e1.vec[1]];
    if (i % 4 === 0) {
      Rp.dot(p, { r: 2, fill: ink('plum'), opacity: 0.5 });
      Rp.line(p, q, { stroke: ink('plum'), w: 1, dash: '3 3', opacity: 0.8, noCheck: true });
    }
    Rp.dot(q, { r: 2.4, fill: ink('green') });
  });
  Rp.line([-6 * e1.vec[0], -6 * e1.vec[1]], [6 * e1.vec[0], 6 * e1.vec[1]], { stroke: ink('green'), w: 1.6 });
  Rp.label([5.2 * e1.vec[0], 5.2 * e1.vec[1]], 6, -8, 'PC1', { fill: ink('green'), weight: 700, knock: true });
  fig.text(30, 338, `Variances along the axes: ${r2(e1.val)} and ${r2(e2.val)}. PC1 keeps ${Math.round(ratio * 100)}% of the total.`, { weight: 700 });
  fig.text(30, 355, 'Green: PC1, the covariance eigenvector with the largest eigenvalue.', { fill: SOFT });
  fig.text(30, 372, 'Olive: PC2, perpendicular to PC1. Axis arrows are two standard deviations long.', { fill: SOFT });
  fig.text(30, 389, 'Dashed plum: every 4th point travels the shortest way onto the PC1 line.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-pca.svg`);
}

// ---------------------------------------------------------------- 12. covariance ellipse and whitening
{
  const S = [[4, 2], [2, 3]];
  const [e1, e2] = eigSym(S);
  const M = [[e1.vec[0] * Math.sqrt(e1.val), e2.vec[0] * Math.sqrt(e2.val)], [e1.vec[1] * Math.sqrt(e1.val), e2.vec[1] * Math.sqrt(e2.val)]];
  const whiten = (p) => [(p[0] * e1.vec[0] + p[1] * e1.vec[1]) / Math.sqrt(e1.val), (p[0] * e2.vec[0] + p[1] * e2.vec[1]) / Math.sqrt(e2.val)];
  const pts = { P: [2, 2], Q: [2, -2] };
  const dm = (z) => Math.hypot(z[0], z[1]);
  const fig = new Fig(
    'fig-mg-covariance-whitening',
    'A covariance matrix draws an ellipse, and whitening turns it into a circle where distance is Mahalanobis distance',
    `Left: contours of a Gaussian with covariance [[4,2],[2,3]]. The ellipses mark Mahalanobis distance 1 and 2, with axes along the eigenvectors. Points P = (2,2) and Q = (2,-2) are both ${r2(Math.hypot(2, 2))} from the centre in a straight line, but their Mahalanobis distances are ${r2(dm(whiten(pts.P)))} and ${r2(dm(whiten(pts.Q)))}. Right: after whitening the ellipses are circles and ordinary distance equals Mahalanobis distance.`,
    395,
  );
  fig.kicker(30, 34, 'Before: data space');
  fig.kicker(340, 34, 'After whitening: z = L^-1/2 V^T x');
  const Lp = new Plot(fig, { x: 30, y: 46, w: 280, h: 250, xr: [-5, 5], yr: [-5, 5], grid: 1, ticks: 1 });
  const Rp = new Plot(fig, { x: 340, y: 46, w: 280, h: 250, xr: [-3, 3], yr: [-3, 3], grid: 1, ticks: 1 });
  [2, 1].forEach((k) => {
    Lp.poly(circlePts(M, 90, k), { fill: k === 2 ? fill('violet') : 'none', stroke: ink('violet'), w: 1.4, opacity: 0.8 });
    Rp.poly(circlePts([[1, 0], [0, 1]], 90, k), { fill: k === 2 ? fill('violet') : 'none', stroke: ink('violet'), w: 1.4, opacity: 0.8 });
  });
  Lp.poly(circlePts([[1, 0], [0, 1]], 90, Math.hypot(2, 2)), { stroke: ink('grey'), w: 1.2, dash: '5 4' });
  const ax = (k, v, val) => [k * Math.sqrt(val) * v[0], k * Math.sqrt(val) * v[1]];
  Lp.arrow([0, 0], ax(2, e1.vec, e1.val), { stroke: ink('olive'), w: 2.2, head: 8 });
  Lp.arrow([0, 0], ax(2, e2.vec, e2.val), { stroke: ink('olive'), w: 2.2, head: 8 });
  Lp.label(ax(2, e1.vec, e1.val), 6, -6, 'v1', { fill: ink('olive'), weight: 700 });
  Lp.label(ax(2, e2.vec, e2.val), -8, -4, 'v2', { fill: ink('olive'), weight: 700, anchor: 'end', knock: true });
  Lp.label([-4.9, -4.6], 0, 0, 'dashed: Euclid 2.83', { fill: ink('grey'), weight: 700, knock: true });
  Object.entries(pts).forEach(([n, p]) => {
    Lp.dot(p, { r: 4.5, fill: ink('plum') });
    Lp.label(p, 8, n === 'P' ? -8 : 14, `${n} = (${p[0]},${p[1]})`, { fill: ink('plum'), weight: 700, knock: true });
    const z = whiten(p);
    Rp.dot(z, { r: 4.5, fill: ink('plum') });
    Rp.label(z, 8, z[1] > 0 ? -8 : 14, `${n}: ${r2(dm(z))}`, { fill: ink('plum'), weight: 700, knock: true });
  });
  Rp.label([0.05, 1.05], 4, -3, '1', { fill: ink('violet'), weight: 700, knock: true });
  fig.text(30, 338, `P and Q are 2.83 from the centre; Mahalanobis distance is ${r2(dm(whiten(pts.P)))} for P, ${r2(dm(whiten(pts.Q)))} for Q.`, { weight: 700 });
  fig.text(30, 355, 'Q lies against the correlation, where the data seldom goes, so it is the more unusual point.', { fill: SOFT });
  fig.text(30, 372, 'Violet ellipses: Mahalanobis distance 1 and 2. Dashed grey: equal Euclidean distance.', { fill: SOFT });
  fig.text(30, 389, 'Whitening divides each eigen-direction by its standard deviation: ellipses become circles.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-covariance-whitening.svg`);
}

// ---------------------------------------------------------------- 13. gradient descent and conditioning
{
  const run = (lam, lr, start, steps) => {
    const out = [start];
    let p = start;
    for (let i = 0; i < steps; i++) {
      p = [p[0] - lr * lam[0] * p[0], p[1] - lr * lam[1] * p[1]];
      out.push(p);
    }
    return out;
  };
  const stepsTo = (lam, lr, start, tol) => {
    let p = start;
    for (let i = 1; i < 500; i++) {
      p = [p[0] - lr * lam[0] * p[0], p[1] - lr * lam[1] * p[1]];
      if (Math.hypot(p[0], p[1]) < tol) return i;
    }
    return 500;
  };
  const start = [-4, 1.2];
  const cases = [
    { lam: [1, 1], lr: 0.5, kappa: 1 },
    { lam: [1, 10], lr: 0.18, kappa: 10 },
  ];
  const fig = new Fig(
    'fig-mg-descent-conditioning',
    'A stretched loss bowl makes gradient descent zig-zag and slow, a round bowl does not',
    `Gradient descent on f = 0.5 (a x^2 + b y^2) from (-4, 1.2). Left: a = b = 1, condition number 1, learning rate 0.5, the path runs straight to the minimum in ${stepsTo([1, 1], 0.5, start, 0.1)} steps. Right: a = 1, b = 10, condition number 10, learning rate 0.18, the path zig-zags across the narrow valley and needs ${stepsTo([1, 10], 0.18, start, 0.1)} steps.`,
    395,
  );
  cases.forEach((c, i) => {
    const x = 30 + i * 310;
    fig.kicker(x, 34, i === 0 ? 'Round bowl: kappa = 1' : 'Stretched bowl: kappa = 10');
    const P = new Plot(fig, { x, y: 46, w: 280, h: 180, xr: [-5.5, 5.5], yr: [-4.5, 4.5], grid: 1, ticks: 1 });
    [2, 6, 10].forEach((lv) => {
      P.poly(circlePts([[Math.sqrt((2 * lv) / c.lam[0]), 0], [0, Math.sqrt((2 * lv) / c.lam[1])]], 80), { stroke: ink('grey'), w: 1.2, opacity: 0.7 });
    });
    const path = run(c.lam, c.lr, start, 20);
    P.poly(path, { stroke: ink('indigo'), w: 1.6, close: false });
    path.forEach((p, k) => P.dot(p, { r: k === 0 ? 4.5 : 2.8, fill: ink('indigo') }));
    P.dot([0, 0], { r: 5, fill: 'none', stroke: ink('green') });
    P.label(start, -4, -9, 'start (-4, 1.2)', { fill: INK, weight: 700, knock: true });
    P.label([0, 0], 8, 18, 'minimum', { fill: ink('green'), weight: 700, knock: true });
    const n = stepsTo(c.lam, c.lr, start, 0.1);
    fig.text(x, 262, `f = 0.5 (${c.lam[0]} x^2 + ${c.lam[1]} y^2)`, { weight: 700 });
    fig.text(x, 279, `learning rate ${c.lr}`, { fill: SOFT });
    fig.text(x, 296, `${n} steps to get within 0.1`, { fill: i === 0 ? ink('green') : ink('rose'), weight: 700 });
  });
  console.log(`descent steps: ${stepsTo([1, 1], 0.5, start, 0.1)} and ${stepsTo([1, 10], 0.18, start, 0.1)}`);
  fig.text(30, 330, 'The steepest direction (curvature 10) caps the learning rate; the flat one then crawls.', { weight: 700 });
  fig.text(30, 347, 'Contours: f = 2, 6, 10. The Hessian eigenvalues are the curvatures: 1 and 10.', { fill: SOFT });
  fig.text(30, 364, 'Condition number = largest curvature / smallest. Scaling features moves it toward 1.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-descent-conditioning.svg`);
}

// ---------------------------------------------------------------- 14. same determinant, different conditioning
{
  const fig = new Fig(
    'fig-mg-conditioning-shapes',
    'Two matrices with the same determinant can have very different condition numbers',
    'Left: diag(1, 0.1) turns the unit circle into a thin ellipse: singular values 1 and 0.1, condition number 10, determinant 0.1. Right: diag(0.316, 0.316) turns it into a small circle: singular values 0.316 and 0.316, condition number 1, determinant 0.1. The determinants match but the shapes and the sensitivity do not.',
    345,
  );
  const opt = { y: 46, w: 280, h: 190, xr: [-1.4, 1.4], yr: [-1.4, 1.4], grid: 0.5, ticks: 0.5, tickFmt: (v) => v.toFixed(1) };
  fig.kicker(30, 34, 'A = diag(1, 0.1)');
  fig.kicker(340, 34, 'B = diag(0.316, 0.316)');
  const L = new Plot(fig, { x: 30, ...opt });
  const R = new Plot(fig, { x: 340, ...opt });
  L.poly(circlePts(), { stroke: ink('blue'), w: 1.2, dash: '4 3' });
  L.poly(circlePts([[1, 0], [0, 0.1]], 90), { fill: fill('violet'), stroke: ink('violet'), w: 1.8 });
  R.poly(circlePts(), { stroke: ink('blue'), w: 1.2, dash: '4 3' });
  R.poly(circlePts([[0.316, 0], [0, 0.316]], 90), { fill: fill('violet'), stroke: ink('violet'), w: 1.8 });
  L.label([0.5, 0.1], 0, -14, 'thin: lost direction', { fill: ink('rose'), weight: 700, anchor: 'middle', knock: true });
  R.label([0.316, 0.0], 8, -20, 'small but round', { fill: ink('green'), weight: 700, knock: true });
  fig.text(30, 276, 'sigma = 1, 0.1   kappa = 10   det = 0.1', { weight: 700 });
  fig.text(340, 276, 'sigma = 0.316, 0.316   kappa = 1   det = 0.1', { weight: 700 });
  fig.text(30, 296, 'The y direction is almost lost, so solving A x = b amplifies noise 10 times.', { fill: SOFT });
  fig.text(30, 313, 'Dashed blue: the unit circle. The document example uses 1e-6, which is too thin to draw.', { fill: SOFT });
  fig.text(30, 330, 'kappa = largest singular value / smallest singular value. det alone cannot tell these apart.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-conditioning-shapes.svg`);
}
