#!/usr/bin/env node
import { writeFileSync } from 'node:fs';

const output = process.argv[2] ?? new URL('../independence-rank.svg', import.meta.url);
const id = 'fig-independence-rank';
const c = (token, hex) => `var(--m-${token}, ${hex})`;
const INK = c('ink', '#1a1a1a');
const SOFT = c('ink-soft', '#4a4a4a');
const MUTE = c('ink-mute', '#6f6f6a');
const BLUE = c('blue-ink', '#2f5d9a');
const VIOLET = c('violet-ink', '#5b4fa3');
const GREEN = c('green-ink', '#336b40');
const ROSE = c('rose-ink', '#b0344d');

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

out.push(`<rect x="10" y="10" width="620" height="330" rx="8" fill="${c('panel', '#f3f1e8')}" stroke="${c('panel-edge', '#e4e1d4')}"/>`);
text(32, 36, 'DEPENDENT: RANK 1', { size: 11, spacing: 1.2, fill: ROSE });
text(352, 36, 'INDEPENDENT: RANK 2', { size: 11, spacing: 1.2, fill: GREEN });
line(320, 50, 320, 320, c('panel-edge', '#e4e1d4'), 1);

// left panel: origin (70, 270), 40 px per unit
line(70, 270, 280, 270, MUTE);
line(70, 270, 70, 62, MUTE);
text(78, 290, 'origin', { size: 11, fill: SOFT });
line(50, 310, 180, 50, VIOLET, 1.2, '5 4');
arrow(70, 270, 150, 110, VIOLET, 3);
arrow(70, 270, 110, 190, BLUE, 3);
text(118, 200, 'u = [1, 2]', { size: 12, weight: 700, fill: BLUE });
text(158, 112, 'w = [2, 4] = 2u', { size: 12, weight: 700, fill: VIOLET });
text(32, 328, 'u and w stay on one line', { size: 11, fill: SOFT });

// right panel: origin (390, 270), 60 px per unit
line(390, 270, 600, 270, MUTE);
line(390, 270, 390, 62, MUTE);
text(380, 290, 'origin', { size: 11, fill: SOFT });
out.push(`<polygon points="390,270 510,210 570,90 450,150" fill="${c('blue-fill', '#e6edf6')}" fill-opacity="0.8" stroke="${c('blue-ink', '#2f5d9a')}" stroke-width="1" stroke-dasharray="5 4"/>`);
arrow(390, 270, 510, 210, BLUE, 3);
arrow(390, 270, 450, 150, GREEN, 3);
text(516, 214, 'a = [2, 1]', { size: 12, weight: 700, fill: BLUE });
text(398, 124, 'b = [1, 2]', { size: 12, weight: 700, fill: GREEN });
text(352, 328, 'c1*a + c2*b reaches every point', { size: 11, fill: SOFT });

const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 350" role="img" aria-labelledby="${id}-title ${id}-desc" font-family="JetBrains Mono, ui-monospace, monospace" fill="${INK}">
  <title id="${id}-title">Dependent vectors fill a line, independent vectors fill a plane</title>
  <desc id="${id}-desc">Left panel: vectors u = [1, 2] and w = [2, 4] lie on the same dashed line through the origin because w = 2u, so the rank is 1. Right panel: vectors a = [2, 1] and b = [1, 2] point in different directions, and their combinations fill the whole plane, so the rank is 2.</desc>
${out.map(l => `  ${l}`).join('\n')}
</svg>
`;

writeFileSync(output, svg, 'utf8');
