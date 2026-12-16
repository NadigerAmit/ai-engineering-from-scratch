// Figures for the vector projection guide. Uses the shared kit from the matrix guide.
import { Fig, Plot, INK, SOFT, MUTE, ink, fill, write } from '../../matrix-guide-figures/src/kit.mjs';

const OUT = new URL('../', import.meta.url).pathname;
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const proj = (a, b) => b.map((x) => (dot(a, b) / dot(b, b)) * x);

// Colour roles: blue = A, violet = B, green = projection, rose = leftover (perpendicular part).

// ------------------------------------------------------------ 1. the shadow of A on B
{
  const fig = new Fig(
    'fig-vp-shadow',
    'Projecting A = (3,4) onto B = (1,0) drops a perpendicular and keeps the part along B',
    'A coordinate plot. Vector A = (3,4) in blue, direction B = (1,0) in violet along the x-axis. A dashed rose line drops straight down from the tip of A to the point (3,0) on the x-axis. The green arrow from the origin to (3,0) is the projection of A onto B. The rose vector (0,4) is what is left over, and it meets the x-axis at a right angle.',
    365,
  );
  fig.kicker(30, 34, 'The shadow of A on the line through B');
  const P = new Plot(fig, { x: 30, y: 46, w: 580, h: 235, xr: [-1, 7], yr: [-1, 5], grid: 1, ticks: 1 });
  P.line([-1, 0], [7, 0], { stroke: ink('violet'), w: 4, opacity: 0.25 });
  P.arrow([0, 0], [3, 4], { stroke: ink('blue'), w: 2.6 });
  P.line([3, 4], [3, 0.1], { stroke: ink('rose'), w: 1.8, dash: '5 4' });
  P.arrow([0, 0], [1, 0], { stroke: ink('violet'), w: 3, head: 9 });
  P.arrow([0.05, -0.08], [3, -0.08], { stroke: ink('green'), w: 3 });
  P.rightAngle([3, 0], [-1, 0], [0, 1], 10, { stroke: ink('rose') });
  P.label([3, 4], -8, -4, 'A = (3,4)', { fill: ink('blue'), weight: 700, anchor: 'end', knock: true });
  P.label([1, 0], 2, -10, 'B = (1,0)', { fill: ink('violet'), weight: 700, knock: true });
  P.label([3, 2], 10, 4, 'leftover (0,4)', { fill: ink('rose'), weight: 700, knock: true });
  P.label([3, -0.08], 10, 16, 'proj = (3,0)', { fill: ink('green'), weight: 700, knock: true });
  fig.text(30, 312, 'Projection keeps only the part of A that points along B: 3 units east, 0 north.', { weight: 700 });
  fig.text(30, 329, 'Dashed rose: the "light" falls straight down, at a right angle to B (the shadow idea).', { fill: SOFT });
  fig.text(30, 346, 'Faint violet band: the line through B. The projection always lies on this line.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-shadow.svg`);
}

// ------------------------------------------------------------ 2. diagonal B
{
  const fig = new Fig(
    'fig-vp-diagonal',
    'Projecting A = (3,4) onto the diagonal B = (1,1) gives (3.5,3.5)',
    'A coordinate plot. A = (3,4) in blue and B = (1,1) in violet, with the line through B shown faintly along the diagonal. The green arrow is the projection (3.5,3.5) on that line. A dashed rose segment of length 0.71 joins the tip of A to the tip of the projection and meets the diagonal at a right angle.',
    375,
  );
  fig.kicker(30, 34, 'B points diagonally');
  const P = new Plot(fig, { x: 30, y: 46, w: 580, h: 250, xr: [-1, 7], yr: [-1, 5.5], grid: 1, ticks: 1 });
  P.line([-1, -1], [5.5, 5.5], { stroke: ink('violet'), w: 4, opacity: 0.25 });
  P.arrow([0, 0], [3, 4], { stroke: ink('blue'), w: 2.6 });
  P.arrow([0, 0], [3.5, 3.5], { stroke: ink('green'), w: 3 });
  P.arrow([0, 0], [1, 1], { stroke: ink('violet'), w: 3, head: 9 });
  P.line([3, 4], [3.5, 3.5], { stroke: ink('rose'), w: 1.8, dash: '5 4' });
  P.rightAngle([3.5, 3.5], [-0.707, -0.707], [-0.707, 0.707], 9, { stroke: ink('rose') });
  P.label([3, 4], -8, -4, 'A = (3,4)', { fill: ink('blue'), weight: 700, anchor: 'end', knock: true });
  P.label([1, 1], 12, 16, 'B = (1,1)', { fill: ink('violet'), weight: 700, knock: true });
  P.label([3.5, 3.5], 10, 20, 'proj = (3.5,3.5)', { fill: ink('green'), weight: 700, knock: true });
  P.label([3.3, 3.8], 12, -12, 'leftover (-0.5,0.5)', { fill: ink('rose'), weight: 700, knock: true });
  fig.text(30, 326, 'A.B = 7 and B.B = 2, so the projection is 7/2 x (1,1) = (3.5,3.5).', { weight: 700 });
  fig.text(30, 343, 'The projection is always a multiple of B, so it stays on the violet line.', { fill: SOFT });
  fig.text(30, 360, 'The leftover (-0.5,0.5) is perpendicular to B: (-0.5)(1) + (0.5)(1) = 0.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-diagonal.svg`);
}

// ------------------------------------------------------------ 3. positive, zero, negative
{
  const cases = [
    { t: 'Same side: positive', A: [3, 4], B: [1, 0], r: 'proj = (3,0)', s: 'scalar = +3' },
    { t: 'Perpendicular: zero', A: [3, 0], B: [0, 4], r: 'proj = (0,0)', s: 'scalar = 0' },
    { t: 'Opposite side: negative', A: [-3, 0], B: [1, 0], r: 'proj = (-3,0)', s: 'scalar = -3' },
  ];
  const fig = new Fig(
    'fig-vp-cases',
    'The sign of the dot product decides whether the projection points with B, vanishes, or points against B',
    'Three plots. Left: A = (3,4) and B = (1,0) give projection (3,0), a positive scalar projection of 3. Middle: A = (3,0) and B = (0,4) are perpendicular, so the projection is the zero vector and the scalar projection is 0. Right: A = (-3,0) and B = (1,0) point in opposite directions, so the projection is (-3,0) and the scalar projection is -3.',
    345,
  );
  cases.forEach((c, i) => {
    const x = 25 + i * 200;
    fig.kicker(x + 4, 34, c.t);
    const P = new Plot(fig, { x, y: 46, w: 190, h: 175, xr: [-4, 5], yr: [-2.5, 5], grid: 1, ticks: 2 });
    const p = proj(c.A, c.B);
    const zero = Math.hypot(p[0], p[1]) < 1e-9;
    P.arrow([0, 0], c.A, { stroke: ink('blue'), w: 2.4, head: 8 });
    if (!zero) {
      P.line(c.A, p, { stroke: ink('rose'), w: 1.4, dash: '4 3' });
      P.arrow([0, -0.35], [p[0], p[1] - 0.35], { stroke: ink('green'), w: 3, head: 8 });
    } else {
      P.dot([0, 0], { r: 4.5, fill: ink('green') });
      P.rightAngle([0, 0], [1, 0], [0, 1], 10, { stroke: ink('indigo') });
    }
    P.arrow([0, 0], c.B, { stroke: ink('violet'), w: 2.4, head: 8 });
    P.label(c.A, 6, c.A[0] < 0 ? -8 : -4, 'A', { fill: ink('blue'), weight: 700 });
    P.label(c.B, 8, c.B[1] > 1 ? 4 : -8, 'B', { fill: ink('violet'), weight: 700 });
    fig.text(x + 4, 256, c.r, { fill: ink('green'), weight: 700 });
    fig.text(x + 4, 273, c.s, { weight: 700 });
    fig.text(x + 4, 290, `A.B = ${dot(c.A, c.B)}`, { fill: SOFT });
  });
  fig.text(25, 322, 'Blue: A. Violet: B. Green: projection (shifted down a little so it is visible).', { fill: SOFT });
  write(fig, `${OUT}fig-vp-cases.svg`);
}

// ------------------------------------------------------------ 4. cosine in the triangle
{
  const fig = new Fig(
    'fig-vp-angle',
    'The scalar projection of A onto B equals the length of A times the cosine of the angle',
    'A right triangle. Hypotenuse A = (3,4) of length 5. The adjacent side along B = (1,0) has length 3, which equals 5 times cos of the angle. The opposite side has length 4. The angle theta at the origin is 53.13 degrees and cos theta is 0.6.',
    350,
  );
  fig.kicker(30, 34, 'Right triangle: length of A, cos(theta), and the projection');
  const P = new Plot(fig, { x: 30, y: 46, w: 580, h: 220, xr: [-1, 7], yr: [-0.8, 4.8], grid: 1, ticks: 1 });
  P.poly([[0, 0], [3, 0], [3, 4]], { fill: fill('blue'), stroke: ink('blue'), w: 1.6, opacity: 0.6 });
  P.arrow([0, 0], [3, 4], { stroke: ink('blue'), w: 2.6 });
  P.arrow([0, 0], [1, 0], { stroke: ink('violet'), w: 3, head: 9 });
  P.arc([0, 0], 44, 0, Math.atan2(4, 3), { stroke: ink('indigo') });
  P.rightAngle([3, 0], [-1, 0], [0, 1], 10, { stroke: ink('rose') });
  P.label([1.5, 2], -6, -4, '|A| = 5', { fill: ink('blue'), weight: 700, anchor: 'end', knock: true });
  P.label([2.0, 0], 0, 17, 'adjacent = |A| cos(theta) = 3', { fill: ink('green'), weight: 700, anchor: 'middle' });
  P.label([3, 2], 10, 4, 'opposite = 4', { fill: ink('rose'), weight: 700, knock: true });
  P.label([0, 0], 56, -22, 'theta = 53.13 deg', { fill: ink('indigo'), weight: 700, knock: true });
  P.label([0.5, 0], 0, -8, 'B', { fill: ink('violet'), weight: 700 });
  fig.text(30, 296, 'cos(theta) = 3 / 5 = 0.6, so the scalar projection = |A| cos(theta) = 5 x 0.6 = 3.', { weight: 700 });
  fig.text(30, 313, 'Only the direction of B matters here, not its length: B can be (1,0), (2,0) or (50,0).', { fill: SOFT });
  fig.text(30, 330, 'Cosine (0.6) is the shape of the triangle; the projection (3) is one side.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-angle.svg`);
}

// ------------------------------------------------------------ 5. closest point
{
  const A = [3, 4];
  const fig = new Fig(
    'fig-vp-closest',
    'The projection is the point on the line closest to A, and the leftover is perpendicular',
    'A coordinate plot with A = (3,4) and the line through B = (2,1). Dashed segments connect A to three points of the line. To (2,1) the distance is 3.16, to (4,2) the distance is 2.24, to (6,3) the distance is 3.16. The point (4,2) is the projection of A onto B and the segment to it is perpendicular to the line, so it is the shortest.',
    385,
  );
  fig.kicker(30, 34, 'Which point of the line is nearest to A?');
  const P = new Plot(fig, { x: 30, y: 46, w: 580, h: 255, xr: [-1, 8], yr: [-0.5, 5], grid: 1, ticks: 1 });
  P.line([-1, -0.5], [8, 4], { stroke: ink('violet'), w: 4, opacity: 0.25 });
  [[2, 1], [6, 3]].forEach((q) => P.line(A, q, { stroke: ink('grey'), w: 1.4, dash: '4 3' }));
  P.line(A, [4, 2], { stroke: ink('rose'), w: 2.4 });
  P.rightAngle([4, 2], [-0.894, -0.447], [-0.447, 0.894], 10, { stroke: ink('rose') });
  [[2, 1], [6, 3]].forEach((q) => P.dot(q, { r: 4, fill: ink('grey') }));
  P.dot([4, 2], { r: 5, fill: ink('green') });
  P.dot(A, { r: 4.5, fill: ink('blue') });
  P.label(A, 10, -4, 'A = (3,4)', { fill: ink('blue'), weight: 700, knock: true });
  P.label([2, 1], -6, 18, '(2,1)', { fill: ink('grey'), weight: 700, anchor: 'end', knock: true });
  P.label([6, 3], 10, 4, '(6,3)', { fill: ink('grey'), weight: 700, knock: true });
  P.label([4, 2], 10, 18, '(4,2) = projection', { fill: ink('green'), weight: 700, knock: true });
  P.label([2.5, 2.5], -8, -4, 'distance 3.16', { fill: ink('grey'), weight: 700, anchor: 'end', knock: true });
  P.label([4.5, 3.5], 10, -4, 'distance 3.16', { fill: ink('grey'), weight: 700, knock: true });
  P.label([3.5, 3], -6, 4, '2.24', { fill: ink('rose'), weight: 700, anchor: 'end', knock: true });
  fig.text(30, 332, 'The shortest segment from A to the line is the perpendicular one.', { weight: 700 });
  fig.text(30, 349, 'It ends at the projection, which is why least squares uses projection.', { fill: SOFT });
  fig.text(30, 366, 'Faint violet band: the line through B = (2,1). Rose: shortest distance, sqrt(5) = 2.24.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-closest.svg`);
}

// ------------------------------------------------------------ 6. decomposition
{
  const fig = new Fig(
    'fig-vp-decomposition',
    'A splits into a part along B and a part perpendicular to B, and the two parts add back to A',
    'A coordinate plot with A = (3,4) and B = (2,1). The parallel part is (4,2) along B, drawn in green. The perpendicular part is (-1,2), drawn in rose from the origin and again from the tip of the green arrow. Together they form a rectangle whose diagonal is A. The right angle at the origin shows the two parts are perpendicular.',
    385,
  );
  fig.kicker(30, 34, 'A = parallel part + perpendicular part');
  const P = new Plot(fig, { x: 30, y: 46, w: 580, h: 255, xr: [-2, 7], yr: [-0.5, 5], grid: 1, ticks: 1 });
  P.line([-2, -1], [7, 3.5], { stroke: ink('violet'), w: 4, opacity: 0.2 });
  P.arrow([0, 0], [-1, 2], { stroke: ink('rose'), w: 2.2, dash: '5 4' });
  P.line([-1, 2], [3, 4], { stroke: ink('green'), w: 1.4, dash: '4 3' });
  P.arrow([4, 2], [3, 4], { stroke: ink('rose'), w: 2.4, head: 8 });
  P.arrow([0, 0], [4, 2], { stroke: ink('green'), w: 3 });
  P.arrow([0, 0], [3, 4], { stroke: ink('blue'), w: 2.6 });
  P.arrow([0, 0], [2, 1], { stroke: ink('violet'), w: 3, head: 9 });
  P.rightAngle([0, 0], [0.894, 0.447], [-0.447, 0.894], 11, { stroke: ink('indigo') });
  P.label([3, 4], 10, -4, 'A = (3,4)', { fill: ink('blue'), weight: 700, knock: true });
  P.label([2, 1], 4, 18, 'B = (2,1)', { fill: ink('violet'), weight: 700, knock: true });
  P.label([4, 2], 10, 16, 'parallel (4,2)', { fill: ink('green'), weight: 700, knock: true });
  P.label([-1, 2], -6, -6, 'perp (-1,2)', { fill: ink('rose'), weight: 700, knock: true });
  fig.text(30, 332, '(4,2) + (-1,2) = (3,4). The parts are perpendicular: (4)(-1) + (2)(2) = 0.', { weight: 700 });
  fig.text(30, 349, 'The two parts and A form a right triangle, so 25 = 20 + 5 (Pythagoras).', { fill: SOFT });
  fig.text(30, 366, 'Dashed copies complete the rectangle; "perp" means perpendicular part.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-decomposition.svg`);
}

// ------------------------------------------------------------ 7. B scale does not matter
{
  const A = [3, 4];
  const Bs = [
    { B: [1, 0.5], c: 'blue' },
    { B: [2, 1], c: 'violet' },
    { B: [4, 2], c: 'plum' },
  ];
  const fig = new Fig(
    'fig-vp-scale',
    'Scaling B changes its length but not the projection of A onto it',
    'A coordinate plot with A = (3,4) and three versions of B on the same line: (1,0.5), (2,1) and (4,2). Each gives the same projection (4,2). The calculation uses 4 times (1,0.5), 2 times (2,1), and 1 times (4,2), so the longer B is, the smaller the multiplier.',
    385,
  );
  fig.kicker(30, 34, 'Three different B, one projection');
  const P = new Plot(fig, { x: 30, y: 46, w: 330, h: 255, xr: [-1, 6], yr: [-0.5, 5], grid: 1, ticks: 1 });
  P.line([-1, -0.5], [6, 3], { stroke: ink('grey'), w: 3, opacity: 0.25 });
  P.arrow([0, 0], A, { stroke: ink('blue'), w: 2.4 });
  P.line(A, [4, 2], { stroke: ink('rose'), w: 1.4, dash: '4 3' });
  Bs.forEach((b, i) => P.arrow([0, -0.1 - i * 0.18], [b.B[0], b.B[1] - 0.1 - i * 0.18], { stroke: ink(b.c), w: 2.6, head: 8 }));
  P.dot([4, 2], { r: 5, fill: ink('green') });
  P.label(A, 8, -2, 'A', { fill: ink('blue'), weight: 700 });
  P.label([4, 2], 10, 18, 'proj (4,2)', { fill: ink('green'), weight: 700, knock: true });
  const rows = [
    ['B = (1,0.5):', 'A.B = 5, B.B = 1.25', '5 / 1.25 = 4: 4B = (4,2)', 'blue'],
    ['B = (2,1):', 'A.B = 10, B.B = 5', '10 / 5 = 2: 2B = (4,2)', 'violet'],
    ['B = (4,2):', 'A.B = 20, B.B = 20', '20 / 20 = 1: 1B = (4,2)', 'plum'],
  ];
  rows.forEach((r, i) => {
    const y = 78 + i * 70;
    fig.text(385, y, r[0], { fill: ink(r[3]), weight: 700 });
    fig.text(385, y + 17, r[1], { fill: SOFT });
    fig.text(385, y + 34, r[2], { weight: 700 });
  });
  fig.text(385, 290, 'The ratio (A.B)/(B.B) adjusts for', { fill: SOFT });
  fig.text(385, 307, 'the length of B automatically.', { fill: SOFT });
  fig.text(30, 332, 'Only the direction of B (the line it defines) decides the projection.', { weight: 700 });
  fig.text(30, 349, 'The coloured arrows are shifted down slightly so that you can see all three.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-scale.svg`);
}

// ------------------------------------------------------------ 8. PCA style projection
{
  let seed = 11;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
  const th = (30 * Math.PI) / 180;
  const u = [Math.cos(th), Math.sin(th)];
  const v = [-Math.sin(th), Math.cos(th)];
  const pts = Array.from({ length: 14 }, (_, i) => {
    const t = -4.2 + (8.4 * i) / 13 + (rnd() - 0.5) * 0.5;
    const s = (rnd() - 0.5) * 1.6;
    return [t * u[0] + s * v[0], t * u[1] + s * v[1]];
  });
  const scores = pts.map((p) => dot(p, u));
  const total = pts.reduce((s, p) => s + dot(p, p), 0);
  const kept = scores.reduce((s, x) => s + x * x, 0);
  const keptPct = Math.round((100 * kept) / total);
  console.log(`vp-pca: kept ${keptPct}%`);
  const fig = new Fig(
    'fig-vp-pca',
    'Projecting data onto one direction turns each 2D point into a single number',
    `A scatter of 14 points stretched along a direction u at 30 degrees. Each point is projected onto the line through u with a dashed segment. The projected positions, measured as the dot product with the unit vector u, are the new one-dimensional coordinates. About ${keptPct} percent of the squared distance from the centre is kept.`,
    385,
  );
  fig.kicker(30, 34, 'Dimensionality reduction by projection');
  const P = new Plot(fig, { x: 30, y: 46, w: 580, h: 255, xr: [-6, 6], yr: [-2.7, 3.3], grid: 1, ticks: 2 });
  P.line([-5.6 * u[0], -5.6 * u[1]], [5.6 * u[0], 5.6 * u[1]], { stroke: ink('violet'), w: 1.6 });
  pts.forEach((p, i) => {
    const q = [scores[i] * u[0], scores[i] * u[1]];
    P.line(p, q, { stroke: ink('rose'), w: 1, dash: '3 3', opacity: 0.8, noCheck: true });
    P.dot(q, { r: 3, fill: ink('green') });
  });
  pts.forEach((p) => P.dot(p, { r: 3.6, fill: ink('plum') }));
  P.arrow([0, 0], u, { stroke: ink('violet'), w: 3, head: 9 });
  P.label(u, 40, 32, 'u (unit vector)', { fill: ink('violet'), weight: 700, knock: true });
  P.label([4.9 * u[0], 4.9 * u[1]], 10, -14, 'projected data', { fill: ink('green'), weight: 700, knock: true });
  fig.text(30, 332, `New coordinate = scalar projection x . u. About ${keptPct}% of the spread survives.`, { weight: 700 });
  fig.text(30, 349, 'Plum: original 2D points. Green: their projections. Dashed rose: what is thrown away.', { fill: SOFT });
  fig.text(30, 366, 'PCA chooses u so that as little as possible is thrown away.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-pca.svg`);
}

// ------------------------------------------------------------ 9. embeddings
{
  const A = [0.8, 0.6];
  const fig = new Fig(
    'fig-vp-embedding',
    'Two embedding examples: projection onto a reference axis, and projection onto a parallel vector',
    'Two plots with the embedding A = (0.8,0.6). Left: projection onto B = (1,0) gives (0.8,0), the part of A along the chosen axis. Right: B = (0.4,0.3) points in the same direction as A, so the projection of A onto B is A itself, (0.8,0.6), and the cosine similarity is 1.',
    355,
  );
  const o = { y: 46, w: 280, h: 215, xr: [-0.2, 1.3], yr: [-0.2, 1.0], grid: 0.25, ticks: 0.25, tickFmt: (v) => v.toFixed(2) };
  fig.kicker(30, 34, 'Reference axis B = (1,0)');
  fig.kicker(340, 34, 'Parallel vector B = (0.4,0.3)');
  const L = new Plot(fig, { x: 30, ...o });
  const R = new Plot(fig, { x: 340, ...o });
  L.arrow([0, 0], A, { stroke: ink('blue'), w: 2.6 });
  L.line(A, [0.8, 0], { stroke: ink('rose'), w: 1.6, dash: '4 3' });
  L.arrow([0, -0.03], [0.8, -0.03], { stroke: ink('green'), w: 3 });
  L.arrow([0, 0], [1, 0], { stroke: ink('violet'), w: 1.6, head: 8, dash: '5 4' });
  L.label(A, -8, -4, 'A = (0.8,0.6)', { fill: ink('blue'), weight: 700, anchor: 'end', knock: true });
  L.label([0.8, 0], 6, -14, 'proj = (0.8,0)', { fill: ink('green'), weight: 700, knock: true });
  R.arrow([0, 0], A, { stroke: ink('blue'), w: 2.6 });
  R.arrow([0, 0], [0.4, 0.3], { stroke: ink('violet'), w: 3.4, head: 9 });
  R.dot(A, { r: 6, fill: 'none', stroke: ink('green') });
  R.label(A, -10, -4, 'A = proj = (0.8,0.6)', { fill: ink('blue'), weight: 700, anchor: 'end', knock: true });
  R.label([0.4, 0.3], 10, 16, 'B = (0.4,0.3)', { fill: ink('violet'), weight: 700, knock: true });
  fig.text(30, 296, 'Left: A.B = 0.8, B.B = 1: proj = 0.8 B', { weight: 700 });
  fig.text(340, 296, 'Right: A.B = 0.5, B.B = 0.25: proj = 2B', { weight: 700 });
  fig.text(30, 318, 'The ring on the right marks the projection landing exactly on the tip of A.', { fill: SOFT });
  fig.text(30, 335, 'These are made-up 2D "embeddings"; real embeddings have hundreds of dimensions.', { fill: SOFT });
  write(fig, `${OUT}fig-vp-embedding.svg`);
}

// ------------------------------------------------------------ 10. 3D: projecting onto a plane
{
  const fig = new Fig(
    'fig-vp-plane-3d',
    'In 3D, projecting A = (2,3,4) onto the floor plane keeps (2,3,0) and drops the height',
    'An oblique 3D drawing with x, y and z axes. The floor is the xy-plane, drawn as a shaded parallelogram. A = (2,3,4) rises above the floor. A dashed rose line drops straight down from the tip of A to the floor point (2,3,0). The green arrow from the origin to (2,3,0) is the projection of A onto the plane, and the rose leftover (0,0,4) is perpendicular to the plane.',
    440,
  );
  fig.kicker(30, 34, 'Project onto a plane instead of a line');
  const s = 52;
  const ox = 125;
  const oy = 295;
  const ex = [-0.5, -0.5];
  const ey = [1, 0.15];
  const ez = [0, 1];
  const Pt = (v) => [ox + s * (v[0] * ex[0] + v[1] * ey[0] + v[2] * ez[0]), oy - s * (v[0] * ex[1] + v[1] * ey[1] + v[2] * ez[1])];
  const axis = (v, name, dx, dy) => {
    const a = Pt([0, 0, 0]);
    const b = Pt(v);
    fig.line(a[0], a[1], b[0], b[1], { stroke: MUTE, w: 1.2, noCheck: true });
    fig.text(b[0] + dx, b[1] + dy, name, { fill: MUTE });
  };
  const O = Pt([0, 0, 0]);
  fig.poly([O, Pt([3, 0, 0]), Pt([3, 4, 0]), Pt([0, 4, 0])], { fill: fill('violet'), stroke: ink('violet'), w: 1.2, dash: '5 4', opacity: 0.8 });
  axis([2.7, 0, 0], 'x', -14, 4);
  axis([0, 5, 0], 'y', 6, 4);
  axis([0, 0, 4.7], 'z', 6, 4);
  const a = Pt([2, 3, 4]);
  const p = Pt([2, 3, 0]);
  fig.line(a[0], a[1], p[0], p[1], { stroke: ink('rose'), w: 1.8, dash: '5 4' });
  fig.arrow(O[0], O[1], a[0], a[1], { stroke: ink('blue'), w: 2.6 });
  fig.arrow(O[0], O[1], p[0], p[1], { stroke: ink('green'), w: 3 });
  fig.circle(p[0], p[1], 4, { fill: ink('green') });
  fig.text(a[0] + 10, a[1] + 4, 'A = (2,3,4)', { fill: ink('blue'), weight: 700, knock: true });
  fig.text(p[0] + 10, p[1] + 18, 'proj = (2,3,0)', { fill: ink('green'), weight: 700, knock: true });
  fig.text((a[0] + p[0]) / 2 + 8, (a[1] + p[1]) / 2 + 4, 'leftover (0,0,4)', { fill: ink('rose'), weight: 700, knock: true });
  fig.text(ox + 120, 70, 'violet floor: the xy-plane', { fill: ink('violet'), weight: 700 });
  fig.text(30, 388, 'Projecting onto the xy-plane just zeroes the height: (2,3,4) -> (2,3,0).', { weight: 700 });
  fig.text(30, 404, 'The leftover points straight up, perpendicular to the whole floor.', { fill: SOFT });
  fig.text(30, 420, 'x points toward the viewer (oblique view).', { fill: SOFT });
  write(fig, `${OUT}fig-vp-plane-3d.svg`);
}
