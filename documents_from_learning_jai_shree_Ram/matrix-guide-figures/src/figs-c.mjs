// Figures for the foundation chapter of the matrix guide: vectors and the dot product.
import { Fig, Plot, INK, SOFT, MUTE, ink, fill, write } from './kit.mjs';

const OUT = new URL('../', import.meta.url).pathname;
const r2 = (v) => (Math.round(v * 100) / 100).toFixed(2);

// ---------------------------------------------------------------- vector basics
{
  const fig = new Fig(
    'fig-mg-vector-basics',
    'Vectors add tip to tail, scale along their own line, and have a length from Pythagoras',
    'Left: u = (3,1) followed by v = (1,2) ends at u + v = (4,3); the dashed path v then u ends at the same point. Right: a = (3,4) has length 5 because its legs are 3 and 4. Half of a is (1.5,2) on the same line, and minus a is (-3,-4) pointing the opposite way.',
    385,
  );
  fig.kicker(30, 34, 'Add: tip to tail');
  fig.kicker(340, 34, 'Scale and measure');
  const L = new Plot(fig, { x: 30, y: 46, w: 280, h: 250, xr: [-1, 6], yr: [-1, 5], grid: 1, ticks: 1 });
  L.arrow([0, 0], [3, 1], { stroke: ink('blue'), w: 2.6 });
  L.arrow([3, 1], [4, 3], { stroke: ink('violet'), w: 2.6 });
  L.arrow([0, 0], [1, 2], { stroke: ink('violet'), w: 1.4, dash: '5 4', head: 7 });
  L.arrow([1, 2], [4, 3], { stroke: ink('blue'), w: 1.4, dash: '5 4', head: 7 });
  L.arrow([0, 0], [4, 3], { stroke: ink('green'), w: 2.6 });
  L.label([3, 1], 4, 16, 'u = (3,1)', { fill: ink('blue'), weight: 700, anchor: 'start' });
  L.label([4, 3], 10, 3, 'u + v = (4,3)', { fill: ink('green'), weight: 700 });
  L.label([3.55, 2.0], 8, 4, 'v = (1,2)', { fill: ink('violet'), weight: 700, knock: true });
  const R = new Plot(fig, { x: 340, y: 46, w: 280, h: 250, xr: [-4, 5], yr: [-5, 5], grid: 1, ticks: 1 });
  R.arrow([0, 0], [-3, -4], { stroke: ink('violet'), w: 1.8, head: 8 });
  R.line([0, 0], [3, 0], { stroke: ink('plum'), w: 1.4, dash: '4 3' });
  R.line([3, 0], [3, 4], { stroke: ink('plum'), w: 1.4, dash: '4 3' });
  R.arrow([0, 0], [3, 4], { stroke: ink('green'), w: 2.6 });
  R.arrow([0, 0], [1.5, 2], { stroke: ink('violet'), w: 3.4, head: 8 });
  R.label([3, 4], 8, 3, 'a = (3,4)', { fill: ink('green'), weight: 700 });
  R.label([1.5, 3], 0, 0, 'length 5', { fill: ink('green'), weight: 700, anchor: 'end', knock: true });
  R.label([3, 0], 6, 16, '3', { fill: ink('plum'), weight: 700 });
  R.label([3, 2], 6, 4, '4', { fill: ink('plum'), weight: 700 });
  R.label([1.5, 2], 8, 14, '0.5 a', { fill: ink('violet'), weight: 700, knock: true });
  R.label([-3, -4], 8, 4, '-a = (-3,-4)', { fill: ink('violet'), weight: 700, knock: true });
  fig.text(30, 338, 'Adding vectors adds each coordinate: (3,1) + (1,2) = (4,3), in either order.', { weight: 700 });
  fig.text(30, 355, 'Multiplying by a number stretches, shrinks (0.5 a), or flips (-a) along the same line.', { fill: SOFT });
  fig.text(30, 372, 'Length of (3,4) = sqrt(3^2 + 4^2) = 5: the right-triangle rule.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-vector-basics.svg`);
}

// ---------------------------------------------------------------- dot product and angle
{
  const a = [3, 1];
  const cases = [
    { b: [1, 2], t: 'Similar direction' },
    { b: [-1, 3], t: 'Perpendicular' },
    { b: [-2, -1], t: 'Opposite direction' },
  ];
  const fig = new Fig(
    'fig-mg-dot-product',
    'The dot product is positive for similar directions, zero at a right angle, and negative for opposite directions',
    'Three plots with a = (3,1). With b = (1,2) the dot product is 5, cos is 0.71 and the angle is 45 degrees; the dashed line shows b projected onto a. With b = (-1,3) the dot product is 0 and the angle is 90 degrees. With b = (-2,-1) the dot product is -7, cos is -0.99 and the angle is about 172 degrees.',
    325,
  );
  cases.forEach((c, i) => {
    const x = 35 + i * 200;
    const dot = a[0] * c.b[0] + a[1] * c.b[1];
    const na = Math.hypot(a[0], a[1]);
    const nb = Math.hypot(c.b[0], c.b[1]);
    const cos = dot / (na * nb);
    const ang = (Math.acos(cos) * 180) / Math.PI;
    fig.kicker(x + 4, 34, c.t);
    const P = new Plot(fig, { x, y: 46, w: 170, h: 170, xr: [-4, 4], yr: [-4, 4], grid: 1, ticks: 2 });
    P.arrow([0, 0], a, { stroke: ink('blue'), w: 2.6, head: 8 });
    P.arrow([0, 0], c.b, { stroke: ink('violet'), w: 2.6, head: 8 });
    P.label(a, 6, 14, 'a', { fill: ink('blue'), weight: 700 });
    P.label(c.b, c.b[0] < 0 ? -10 : 6, c.b[1] < 0 ? 14 : -6, 'b', { fill: ink('violet'), weight: 700 });
    if (i === 0) {
      const k = dot / (na * na);
      const p = [a[0] * k, a[1] * k];
      P.line(c.b, p, { stroke: ink('plum'), w: 1.4, dash: '4 3' });
      P.dot(p, { r: 3.5, fill: ink('green') });
    }
    if (i === 1) P.rightAngle([0, 0], [a[0] / na, a[1] / na], [c.b[0] / nb, c.b[1] / nb], 11, { stroke: ink('indigo') });
    else {
      const a1 = Math.atan2(a[1], a[0]);
      let a2 = Math.atan2(c.b[1], c.b[0]);
      while (a2 - a1 > Math.PI) a2 -= 2 * Math.PI;
      while (a2 - a1 < -Math.PI) a2 += 2 * Math.PI;
      P.arc([0, 0], i === 0 ? 30 : 22, a1, a2, { stroke: ink('indigo') });
    }
    fig.text(x + 4, 256, `a . b = ${dot}`, { weight: 700 });
    fig.text(x + 4, 273, `cos = ${r2(cos)}`, { fill: SOFT });
    fig.text(x + 4, 290, `angle = ${Math.round(ang)} degrees`, { fill: ink('indigo'), weight: 700 });
  });
  fig.text(35, 312, 'Green dot: b projected onto a. Indigo: the angle between the vectors.', { fill: SOFT });
  write(fig, `${OUT}fig-mg-dot-product.svg`);
}
