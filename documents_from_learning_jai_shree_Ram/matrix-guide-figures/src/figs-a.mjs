// Figures for the basic and intermediate sections of the matrix guide.
import { Fig, Plot, INK, SOFT, MUTE, ink, fill, mul, det2, matmul, circlePts, write } from './kit.mjs';

const OUT = new URL('../', import.meta.url).pathname;
const sq = [[0, 0], [1, 0], [1, 1], [0, 1]];
const img = (M, pts = sq) => pts.map((p) => mul(M, p));
const sgn = (v) => (v > 0 ? '+' : v < 0 ? '-' : '');

// ---------------------------------------------------------------- 1. area scaling
{
  const A = [[2, 3], [1, 4]];
  const fig = new Fig(
    'fig-mg-area-scaling',
    'A 2x2 matrix turns the unit square into a parallelogram of area |det A|',
    'Left plot: the unit square with corners (0,0), (1,0), (1,1), (0,1) and basis vectors e1 = (1,0) and e2 = (0,1), area 1. Right plot: the matrix A = [[2,3],[1,4]] sends e1 to (2,1) and e2 to (3,4). The square becomes a parallelogram with corners (0,0), (2,1), (5,5), (3,4) and area 5, which equals det(A) = 2*4 - 3*1.',
    380,
  );
  const opt = { y: 50, w: 280, h: 260, xr: [-1, 6], yr: [-1, 6] };
  fig.kicker(30, 34, 'Before: unit square, area 1');
  fig.kicker(340, 34, 'After: A applied, area 5');
  const L = new Plot(fig, { x: 30, ...opt });
  const R = new Plot(fig, { x: 340, ...opt });
  L.poly(sq, { fill: fill('blue'), stroke: ink('blue'), w: 1.6 });
  L.arrow([0, 0], [1, 0], { stroke: ink('blue'), w: 2.6 });
  L.arrow([0, 0], [0, 1], { stroke: ink('blue'), w: 2.6 });
  L.label([1, 0], 4, 15, 'e1', { fill: ink('blue'), weight: 700 });
  L.label([0, 1], -20, 4, 'e2', { fill: ink('blue'), weight: 700 });
  L.label([1.3, 0.55], 0, 0, 'area = 1', { fill: SOFT });
  R.poly(img(A), { fill: fill('violet'), stroke: ink('violet'), w: 1.6 });
  R.poly(sq, { fill: fill('blue'), stroke: ink('blue'), w: 1.2, dash: '5 4', opacity: 0.4 });
  R.arrow([0, 0], [2, 1], { stroke: ink('violet'), w: 2.6 });
  R.arrow([0, 0], [3, 4], { stroke: ink('violet'), w: 2.6 });
  R.label([2, 1], 8, 14, 'A e1 = (2,1)', { fill: ink('violet'), weight: 700, knock: true });
  R.label([3, 4], -8, -8, 'A e2 = (3,4)', { fill: ink('violet'), weight: 700, anchor: 'end', knock: true });
  R.label([3.5, 2.4], 0, 0, 'area = 5', { fill: ink('green'), weight: 700 });
  fig.text(30, 350, 'det(A) = 2*4 - 3*1 = 5: every area is multiplied by 5.', { weight: 700 });
  fig.text(30, 367, 'Columns of A are the images of e1 and e2.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-area-scaling.svg`);
}

// ---------------------------------------------------------------- 2. sign of the determinant
{
  const cases = [
    { M: [[2, 3], [1, 4]], name: 'A', m: '[[2,3],[1,4]]', o: 'orientation kept', a: 'area x 5' },
    { M: [[1, 3], [4, 2]], name: 'B', m: '[[1,3],[4,2]]', o: 'orientation flipped', a: 'area x 10' },
    { M: [[2, 4], [1, 2]], name: 'S', m: '[[2,4],[1,2]]', o: 'plane collapsed', a: 'area x 0' },
  ];
  const fig = new Fig(
    'fig-mg-det-sign',
    'The sign of the determinant tells orientation, and zero means the plane collapses',
    'Three plots of the unit square under a matrix. A = [[2,3],[1,4]] has det +5: e1 then e2 still turns counter-clockwise. B = [[1,3],[4,2]] has det -10: B e1 = (1,4) then B e2 = (3,2) turns clockwise, so orientation flips. S = [[2,4],[1,2]] has det 0: both columns lie on one line and the square collapses to the segment from (0,0) to (6,3).',
    350,
  );
  cases.forEach((c, i) => {
    const x = 25 + i * 200;
    const d = det2(c.M);
    fig.kicker(x + 4, 34, `${c.name}: det = ${d > 0 ? '+' : ''}${d}`);
    const P = new Plot(fig, { x, y: 46, w: 190, h: 190, xr: [-1, 7], yr: [-1, 7], ticks: 2 });
    const e1 = mul(c.M, [1, 0]);
    const e2 = mul(c.M, [0, 1]);
    if (d === 0) {
      P.line([0, 0], [6, 3], { stroke: ink('rose'), w: 4 });
      P.poly(sq, { fill: fill('blue'), stroke: ink('blue'), w: 1.4, opacity: 0.6 });
      P.label([2, 1], 0, 17, 'S e1', { fill: ink('rose'), weight: 700, anchor: 'middle', knock: true });
      P.label([4, 2], 4, 17, 'S e2', { fill: ink('rose'), weight: 700, anchor: 'middle', knock: true });
      P.dot([2, 1], { fill: ink('rose') });
      P.dot([4, 2], { fill: ink('rose') });
    } else {
      P.poly(img(c.M), { fill: fill('violet'), stroke: ink('violet'), w: 1.4 });
      P.poly(sq, { fill: fill('blue'), stroke: ink('blue'), w: 1.4, opacity: 0.6 });
      P.arrow([0, 0], e1, { stroke: ink('violet'), w: 2.2, head: 8 });
      P.arrow([0, 0], e2, { stroke: ink('violet'), w: 2.2, head: 8 });
      const a1 = Math.atan2(e1[1], e1[0]);
      const a2 = Math.atan2(e2[1], e2[0]);
      P.arc([0, 0], 26, a1, a2, { stroke: ink('indigo') });
      P.label(e1, d > 0 ? 6 : -6, d > 0 ? 14 : 14, `${c.name} e1`, { fill: ink('violet'), weight: 700, anchor: d > 0 ? 'start' : 'end', knock: true });
      P.label(e2, d > 0 ? -6 : 6, -6, `${c.name} e2`, { fill: ink('violet'), weight: 700, anchor: d > 0 ? 'end' : 'start', knock: true });
    }
    fig.text(x + 4, 276, c.m, { weight: 700 });
    fig.text(x + 4, 293, c.o, { fill: d === 0 ? ink('rose') : ink('indigo'), weight: 700 });
    fig.text(x + 4, 310, c.a, { fill: SOFT });
  });
  fig.text(25, 336, 'Blue: unit square. Violet: its image. Indigo arc: direction e1 to e2.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-det-sign.svg`);
}

// ---------------------------------------------------------------- 3. standard transformations
{
  const c = Math.cos(Math.PI / 6);
  const s = Math.sin(Math.PI / 6);
  const maps = [
    { t: 'Scale', M: [[2, 0], [0, 3]], m: '[[2,0],[0,3]]' },
    { t: 'Rotate 30 degrees', M: [[c, -s], [s, c]], m: '[[cos,-sin],[sin,cos]]' },
    { t: 'Reflect over x-axis', M: [[1, 0], [0, -1]], m: '[[1,0],[0,-1]]' },
    { t: 'Shear k = 1', M: [[1, 1], [0, 1]], m: '[[1,1],[0,1]]' },
    { t: 'Project onto x-axis', M: [[1, 0], [0, 0]], m: '[[1,0],[0,0]]' },
    { t: 'Rotate 90, then scale x', M: [[0, -2], [1, 0]], m: '[[0,-2],[1,0]]' },
  ];
  const fig = new Fig(
    'fig-mg-standard-maps',
    'Six standard 2x2 transformations acting on the unit square, with their determinants',
    'Six plots of the unit square and its image. Scale diag(2,3) gives a 2 by 3 rectangle, det 6. Rotation by 30 degrees keeps area, det 1. Reflection over the x-axis flips orientation, det -1. Shear with k = 1 slants the square and keeps area, det 1. Projection onto the x-axis collapses the square to a segment, det 0. Rotating 90 degrees then scaling x by 2 gives a 2 by 1 rectangle, det 2.',
    500,
  );
  maps.forEach((m, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    const x = 25 + col * 200;
    const top = 28 + row * 235;
    fig.kicker(x + 4, top + 6, m.t);
    const P = new Plot(fig, { x, y: top + 14, w: 190, h: 150, xr: [-2.5, 3.5], yr: [-1.5, 3.5], ticks: 1 });
    const d = det2(m.M);
    const dr = Math.abs(d) < 1e-9;
    if (!dr) P.poly(img(m.M), { fill: fill('violet'), stroke: ink('violet'), w: 1.6 });
    P.poly(sq, { fill: fill('blue'), stroke: ink('blue'), w: 1.4, opacity: 0.55 });
    if (dr) {
      P.arrow([1, 1], [1, 0.1], { stroke: ink('rose'), w: 1.4, dash: '4 3', head: 7 });
      P.arrow([0, 1], [0, 0.1], { stroke: ink('rose'), w: 1.4, dash: '4 3', head: 7 });
      P.line([0, 0], [1, 0], { stroke: ink('rose'), w: 4.5 });
    }
    const dd = Math.round(d * 100) / 100;
    fig.text(x + 4, top + 14 + 150 + 31, m.m, { weight: 700 });
    fig.text(x + 4, top + 14 + 150 + 48, `det = ${dd}`, { fill: dr ? ink('rose') : d < 0 ? ink('indigo') : ink('green'), weight: 700 });
  });
  write(fig, `${OUT}fig-mg-standard-maps.svg`);
}

// ---------------------------------------------------------------- 4. order matters
{
  const R = [[0, -1], [1, 0]];
  const S = [[2, 0], [0, 1]];
  const fig = new Fig(
    'fig-mg-noncommute',
    'Rotating then scaling gives a different point than scaling then rotating',
    'Both plots start from v = (1,0). Left: rotate 90 degrees first, R v = (0,1), then scale x by 2, S R v = (0,1). Right: scale first, S v = (2,0), then rotate 90 degrees, R S v = (0,2). The two results differ, so matrix multiplication is not commutative.',
    370,
  );
  const opt = { y: 50, w: 280, h: 250, xr: [-1, 3], yr: [-1, 3] };
  fig.kicker(30, 34, 'S R v: rotate first, scale second');
  fig.kicker(340, 34, 'R S v: scale first, rotate second');
  const L = new Plot(fig, { x: 30, ...opt });
  const Rt = new Plot(fig, { x: 340, ...opt });
  L.arrow([0, 0], [1, 0], { stroke: ink('blue'), w: 2.6 });
  L.label([1, 0], 0, 16, 'v = (1,0)', { fill: ink('blue'), weight: 700, anchor: 'start' });
  L.arc([0, 0], 36, 0, Math.PI / 2, { stroke: ink('indigo') });
  L.arrow([0, 0], [0, 1], { stroke: ink('violet'), w: 2.6 });
  L.label([0, 1], 14, 4, 'R v = (0,1)', { fill: ink('violet'), weight: 700 });
  L.dot([0, 1], { r: 7, fill: 'none', stroke: ink('green') });
  L.label([0, 1], 14, -12, 'S R v = (0,1)', { fill: ink('green'), weight: 700 });
  Rt.arrow([0, 0], [1, 0], { stroke: ink('blue'), w: 2.6 });
  Rt.label([0.5, 0], 0, 16, 'v = (1,0)', { fill: ink('blue'), weight: 700, anchor: 'middle' });
  Rt.arrow([0, 0], [2, 0], { stroke: ink('violet'), w: 1.6, dash: '5 4' });
  Rt.label([2, 0], 0, 16, 'S v = (2,0)', { fill: ink('violet'), weight: 700, anchor: 'middle' });
  Rt.arc([0, 0], 70, 0, Math.PI / 2, { stroke: ink('indigo') });
  Rt.arrow([0, 0], [0, 2], { stroke: ink('green'), w: 2.6 });
  Rt.label([0, 2], 10, 4, 'R S v = (0,2)', { fill: ink('green'), weight: 700 });
  const sr = mul(S, mul(R, [1, 0]));
  const rs = mul(R, mul(S, [1, 0]));
  fig.text(30, 332, `S(Rv) = (${sr}),  R(Sv) = (${rs}):  SR is not RS.`, { weight: 700 });
  fig.text(30, 349, 'Indigo arc: the 90 degree rotation. Order of matrices is order of events, right to left.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-noncommute.svg`);
}

// ---------------------------------------------------------------- 5. system: row and column pictures
{
  const fig = new Fig(
    'fig-mg-system-pictures',
    'The system 2x + y = 5, x + 3y = 10 as crossing lines and as a combination of columns',
    'Left: the lines 2x + y = 5 and x + 3y = 10 cross at the point (1,3). Right: the same answer as columns. One copy of column 1 = (2,1) followed by three copies of column 2 = (1,3), which is (3,9), reaches b = (5,10).',
    385,
  );
  fig.kicker(30, 34, 'Row picture: where lines cross');
  fig.kicker(340, 34, 'Column picture: mix the columns');
  const L = new Plot(fig, { x: 30, y: 46, w: 280, h: 260, xr: [-1, 6], yr: [-1, 6] });
  L.line([-0.5, 6], [3, -1], { stroke: ink('blue'), w: 2 });
  L.line([-1, 11 / 3], [6, 4 / 3], { stroke: ink('violet'), w: 2 });
  L.label([0.15, 5.4], 4, 0, '2x + y = 5', { fill: ink('blue'), weight: 700, knock: true });
  L.label([3.2, 2.75], 0, 0, 'x + 3y = 10', { fill: ink('violet'), weight: 700, knock: true });
  L.dot([1, 3], { fill: ink('green'), r: 4.5 });
  L.label([1, 3], 9, -10, '(x, y) = (1, 3)', { fill: ink('green'), weight: 700, knock: true });
  const R = new Plot(fig, { x: 340, y: 46, w: 280, h: 260, xr: [-1, 7], yr: [-1, 11], ticks: 1 });
  R.arrow([0, 0], [1, 3], { stroke: ink('violet'), w: 1.4, dash: '5 4', head: 7 });
  R.arrow([0, 0], [2, 1], { stroke: ink('blue'), w: 2.6 });
  R.arrow([2, 1], [5, 10], { stroke: ink('violet'), w: 2.6 });
  R.arrow([0, 0], [5, 10], { stroke: ink('green'), w: 2.2, dash: '6 4' });
  R.label([2, 1], 8, 14, '1 x col1 = (2,1)', { fill: ink('blue'), weight: 700, knock: true });
  R.label([3.5, 5.5], 8, 0, '3 x col2 = (3,9)', { fill: ink('violet'), weight: 700, knock: true });
  R.label([5, 10], 8, 4, 'b = (5,10)', { fill: ink('green'), weight: 700 });
  R.label([1, 3], 6, -6, 'col2 = (1,3)', { fill: ink('violet'), knock: true });
  fig.text(30, 340, 'det A = 2*3 - 1*1 = 5, not zero, so exactly one solution: x = 1, y = 3.', { weight: 700 });
  fig.text(30, 357, 'Check: 2(1) + 3 = 5 and 1 + 3(3) = 10.', { fill: SOFT });
  fig.text(30, 374, 'Dashed violet: col2 once, for reference. Dashed green: the target b.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-system-pictures.svg`);
}

// ---------------------------------------------------------------- 6. three outcomes
{
  const fig = new Fig(
    'fig-mg-system-cases',
    'Two equations in two unknowns have one solution, none, or infinitely many',
    'Left: x + y = 3 and x - y = 1 cross once at (2,1), det 2 is not zero. Middle: x + y = 1 and x + y = 3 are parallel and never meet, so there is no solution and det is 0. Right: x + y = 2 and 2x + 2y = 4 are the same line, so every point on it is a solution and det is 0.',
    310,
  );
  const o = { y: 46, w: 170, h: 170, xr: [-1, 4], yr: [-1, 4], ticks: 1 };
  fig.kicker(39, 34, 'One solution');
  fig.kicker(239, 34, 'No solution');
  fig.kicker(439, 34, 'Infinitely many');
  const a = new Plot(fig, { x: 35, ...o });
  a.line([-1, 4], [4, -1], { stroke: ink('blue'), w: 2 });
  a.line([0, -1], [4, 3], { stroke: ink('violet'), w: 2 });
  a.dot([2, 1], { fill: ink('green'), r: 4.5 });
  a.label([2, 1], 8, -8, '(2, 1)', { fill: ink('green'), weight: 700, knock: true });
  const b = new Plot(fig, { x: 235, ...o });
  b.line([-1, 2], [2, -1], { stroke: ink('rose'), w: 2 });
  b.line([-1, 4], [4, -1], { stroke: ink('rose'), w: 2, dash: '5 4' });
  const c = new Plot(fig, { x: 435, ...o });
  c.line([-1, 3], [3, -1], { stroke: ink('amber'), w: 5, opacity: 0.35 });
  c.line([-1, 3], [3, -1], { stroke: ink('blue'), w: 1.6 });
  c.line([-0.5, 2.5], [2.5, -0.5], { stroke: ink('violet'), w: 1.6, dash: '5 4' });
  const rows = [
    ['x + y = 3', 'x - y = 1', 'det = 2'],
    ['x + y = 1', 'x + y = 3', 'det = 0'],
    ['x + y = 2', '2x + 2y = 4', 'det = 0'],
  ];
  rows.forEach((r, i) => {
    const x = 39 + i * 200;
    fig.text(x, 254, r[0], { fill: i === 1 ? ink('rose') : ink('blue'), weight: 700 });
    fig.text(x, 271, r[1], { fill: i === 1 ? ink('rose') : ink('violet'), weight: 700 });
    fig.text(x, 288, r[2], { fill: i === 0 ? ink('green') : ink('rose'), weight: 700 });
  });
  write(fig, `${OUT}fig-mg-system-cases.svg`);
}

// ---------------------------------------------------------------- 7. least squares is projection
{
  const fig = new Fig(
    'fig-mg-lstsq-projection',
    'Least squares drops a perpendicular: the best fit is the projection onto what the model can reach',
    'Left: points (1,1), (2,2), (3,2) and the best line y = 0.667 + 0.5 t. The fitted values are 1.167, 1.667, 2.167 and the vertical residuals are -0.167, 0.333, -0.167, which sum to zero. Right: projecting b = (3,4) onto the line through a = (2,1) gives p = (4,2). The residual b - p = (-1,2) meets the line at a right angle.',
    390,
  );
  fig.kicker(30, 34, 'Fit a line to 3 points');
  fig.kicker(340, 34, 'Project b onto the line through a');
  const L = new Plot(fig, { x: 30, y: 46, w: 280, h: 250, xr: [-0.5, 4], yr: [-0.5, 3.5], grid: 1, ticks: 1 });
  const b0 = 2 / 3;
  const b1 = 0.5;
  L.line([-0.5, b0 - 0.25], [4, b0 + 2], { stroke: ink('green'), w: 2 });
  [[1, 1], [2, 2], [3, 2]].forEach(([t, y]) => {
    const yh = b0 + b1 * t;
    L.line([t, y], [t, yh], { stroke: ink('rose'), w: 1.6, dash: '4 3' });
    L.dot([t, yh], { r: 4, fill: 'none', stroke: ink('green') });
    L.dot([t, y], { r: 4.5, fill: ink('plum') });
  });
  L.label([3, 2], -8, -9, 'data', { fill: ink('plum'), weight: 700, anchor: 'end', knock: true });
  L.label([4, b0 + 2], -4, 16, 'y = 0.667 + 0.5 t', { fill: ink('green'), weight: 700, anchor: 'end', knock: true });
  L.label([1, 1], 6, 18, 'residual', { fill: ink('rose'), weight: 700, knock: true });
  const R = new Plot(fig, { x: 340, y: 46, w: 280, h: 250, xr: [-2, 6], yr: [-1, 5], grid: 1, ticks: 1 });
  R.line([-2, -1], [6, 3], { stroke: ink('blue'), w: 1.2, dash: '5 4' });
  R.arrow([0, 0], [2, 1], { stroke: ink('blue'), w: 2.6 });
  R.arrow([0, 0], [3, 4], { stroke: ink('violet'), w: 2.6 });
  R.arrow([0, 0], [4, 2], { stroke: ink('green'), w: 2.6 });
  R.arrow([4, 2], [3, 4], { stroke: ink('rose'), w: 2, dash: '5 4', head: 8 });
  R.rightAngle([4, 2], [-0.894, -0.447], [-0.447, 0.894], 10, { stroke: ink('rose') });
  R.label([2, 1], -6, 16, 'a = (2,1)', { fill: ink('blue'), weight: 700, anchor: 'end', knock: true });
  R.label([3, 4], -8, -6, 'b = (3,4)', { fill: ink('violet'), weight: 700, anchor: 'end', knock: true });
  R.label([4, 2], 8, 14, 'p = (4,2)', { fill: ink('green'), weight: 700, knock: true });
  R.label([3.5, 3], 8, 4, 'r = (-1,2)', { fill: ink('rose'), weight: 700, knock: true });
  fig.text(30, 338, 'p = (a.b / a.a) a = (10/5) a = (4,2). The residual r = b - p has r.a = -2 + 2 = 0.', { weight: 700 });
  fig.text(30, 355, 'Left: the line is y projected onto the span of the columns [1, t]; residuals sum to 0.', { fill: SOFT });
  fig.text(30, 372, 'Green rings: fitted values. Dashed rose: residuals, perpendicular to the model space.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-lstsq-projection.svg`);
}
