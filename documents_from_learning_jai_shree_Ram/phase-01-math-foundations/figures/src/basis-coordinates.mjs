#!/usr/bin/env node
import { writeFileSync } from 'node:fs';

const output = process.argv[2] ?? new URL('../basis-coordinates.svg', import.meta.url);
const id = 'fig-basis-coordinates';
const c = (token, hex) => `var(--m-${token}, ${hex})`;
const INK = c('ink', '#1a1a1a');
const SOFT = c('ink-soft', '#4a4a4a');
const MUTE = c('ink-mute', '#6f6f6a');
const BLUE = c('blue-ink', '#2f5d9a');
const GREEN = c('green-ink', '#336b40');
const AMBER = c('amber-ink', '#85590c');
const VIOLET = c('violet-ink', '#5b4fa3');

const out = [];
const text = (x, y, s, o = {}) =>
  out.push(`<text x="${x}" y="${y}" font-size="${o.size ?? 12}"${o.weight ? ` font-weight="${o.weight}"` : ''}${o.spacing ? ` letter-spacing="${o.spacing}"` : ''} fill="${o.fill ?? INK}">${s}</text>`);
const line = (x1, y1, x2, y2, stroke, w = 1.2, dash) =>
  out.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${w}"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`);
const arrow = (x1, y1, x2, y2, stroke, w = 3) => {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const hx = (a, l) => (x2 - l * Math.cos(ang + a)).toFixed(1);
  const hy = (a, l) => (y2 - l * Math.sin(ang + a)).toFixed(1);
  line(x1, y1, (x2 - 8 * Math.cos(ang)).toFixed(1), (y2 - 8 * Math.sin(ang)).toFixed(1), stroke, w);
  out.push(`<polygon points="${x2},${y2} ${hx(0.4, 11)},${hy(0.4, 11)} ${hx(-0.4, 11)},${hy(-0.4, 11)}" fill="${stroke}"/>`);
};
const dot = (x, y) => out.push(`<circle cx="${x}" cy="${y}" r="3.5" fill="${INK}"/>`);

out.push(`<rect x="10" y="10" width="620" height="370" rx="8" fill="${c('panel', '#f3f1e8')}" stroke="${c('panel-edge', '#e4e1d4')}"/>`);
text(32, 36, 'STANDARD BASIS: e1, e2', { size: 11, spacing: 1.2, fill: MUTE });
text(352, 36, 'ANOTHER BASIS: a, b', { size: 11, spacing: 1.2, fill: MUTE });
line(320, 50, 320, 360, c('panel-edge', '#e4e1d4'), 1);

const S = 35;

// left panel: origin (60, 270)
const lx = 60, ly = 270;
line(lx - 10, ly, 290, ly, MUTE);
line(lx, ly + 10, lx, 60, MUTE);
line(lx, ly, lx + 3 * S, ly, AMBER, 1.5, '5 4');
line(lx + 3 * S, ly, lx + 3 * S, ly - 4 * S, VIOLET, 1.5, '5 4');
arrow(lx, ly, lx + S, ly, BLUE, 3);
arrow(lx, ly, lx, ly - S, GREEN, 3);
dot(lx + 3 * S, ly - 4 * S);
text(lx + 3 * S + 8, ly - 4 * S - 4, '[3, 4]', { weight: 700 });
text(lx + 6, ly + 20, 'e1 = [1, 0]', { size: 11, weight: 700, fill: BLUE });
text(lx + 8, ly - S + 4, 'e2 = [0, 1]', { size: 11, weight: 700, fill: GREEN });
text(lx + 56, ly - 8, '3 x e1', { size: 11, fill: AMBER });
text(lx + 3 * S + 8, ly - 2 * S, '4 x e2', { size: 11, fill: VIOLET });
text(32, 345, '[3, 4] = 3*e1 + 4*e2', { size: 12, weight: 700 });
text(32, 365, 'coordinates: (3, 4)', { size: 11, fill: SOFT });

// right panel: origin (370, 270); a = [1, 1], b = [1, -1]
const rx = 370, ry = 270;
line(rx - 10, ry, 610, ry, MUTE);
line(rx, ry + 40, rx, 60, MUTE);
const p1 = [rx + 3.5 * S, ry - 3.5 * S];
const p2 = [rx + 3 * S, ry - 4 * S];
line(rx, ry, p1[0], p1[1], AMBER, 1.5, '5 4');
line(p1[0], p1[1], p2[0], p2[1], VIOLET, 2, '5 4');
arrow(rx, ry, rx + S, ry - S, BLUE, 3);
arrow(rx, ry, rx + S, ry + S, GREEN, 3);
dot(p2[0], p2[1]);
text(p2[0] + 8, p2[1] - 6, '[3, 4]', { weight: 700 });
text(rx + S + 8, ry - S + 14, 'a = [1, 1]', { size: 11, weight: 700, fill: BLUE });
text(rx + S + 8, ry + S + 4, 'b = [1, -1]', { size: 11, weight: 700, fill: GREEN });
text(rx + 90, ry - 66, '3.5 x a', { size: 11, fill: AMBER });
text(p1[0] + 12, p1[1] - 4, '-0.5 x b', { size: 11, fill: VIOLET });
text(352, 345, '[3, 4] = 3.5*a + (-0.5)*b', { size: 12, weight: 700 });
text(352, 365, 'coordinates: (3.5, -0.5)', { size: 11, fill: SOFT });

const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 390" role="img" aria-labelledby="${id}-title ${id}-desc" font-family="JetBrains Mono, ui-monospace, monospace" fill="${INK}">
  <title id="${id}-title">The same point [3, 4] described in two different bases</title>
  <desc id="${id}-desc">Left panel: with the standard basis e1 = [1, 0] and e2 = [0, 1], the point [3, 4] is 3 steps of e1 plus 4 steps of e2, so its coordinates are (3, 4). Right panel: with the basis a = [1, 1] and b = [1, -1], the same point is 3.5 steps of a plus minus 0.5 steps of b, so its coordinates are (3.5, -0.5).</desc>
${out.map(l => `  ${l}`).join('\n')}
</svg>
`;

writeFileSync(output, svg, 'utf8');
