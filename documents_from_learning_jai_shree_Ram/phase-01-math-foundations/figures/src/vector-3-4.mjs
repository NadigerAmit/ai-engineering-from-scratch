#!/usr/bin/env node
import { writeFileSync } from 'node:fs';

const output = process.argv[2] ?? new URL('../vector-3-4.svg', import.meta.url);
const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 390" role="img" aria-labelledby="fig-vector-3-4-title fig-vector-3-4-desc" font-family="JetBrains Mono, ui-monospace, monospace" fill="var(--m-ink, #1a1a1a)">
  <title id="fig-vector-3-4-title">The vector Vector([3, 4]) drawn from the origin</title>
  <desc id="fig-vector-3-4-desc">The x and y axes meet at the origin. A blue vector v ends at (3, 4); amber and violet dashed guides show its x-component 3 and y-component 4. A right-hand key gives its dimension, magnitude 5, direction 53.13 degrees, and unit vector (0.6, 0.8).</desc>
  <rect x="10" y="10" width="620" height="370" rx="8" fill="var(--m-panel, #f3f1e8)" stroke="var(--m-panel-edge, #e4e1d4)"/>
  <text x="32" y="42" font-size="11" letter-spacing="1.2" fill="var(--m-ink-mute, #6f6f6a)">VECTOR AS COORDINATES AND DIRECTION</text>

  <line x1="58" y1="306" x2="282" y2="306" stroke="var(--m-ink-mute, #6f6f6a)" stroke-width="1.2"/>
  <line x1="92" y1="306" x2="92" y2="78" stroke="var(--m-ink-mute, #6f6f6a)" stroke-width="1.2"/>
  <text x="267" y="328" font-size="11" fill="var(--m-ink-soft, #4a4a4a)">x-axis</text>
  <text x="40" y="91" font-size="11" fill="var(--m-ink-soft, #4a4a4a)">y-axis</text>
  <text x="75" y="328" font-size="11" fill="var(--m-ink-soft, #4a4a4a)">origin</text>

  <line x1="92" y1="306" x2="220" y2="306" stroke="var(--m-amber-ink, #85590c)" stroke-width="1.5" stroke-dasharray="5 4"/>
  <line x1="220" y1="306" x2="220" y2="136" stroke="var(--m-violet-ink, #5b4fa3)" stroke-width="1.5" stroke-dasharray="5 4"/>
  <text x="139" y="296" font-size="11" fill="var(--m-amber-ink, #85590c)">x = 3</text>
  <text x="228" y="226" font-size="11" fill="var(--m-violet-ink, #5b4fa3)">y = 4</text>

  <line x1="92" y1="306" x2="220" y2="136" stroke="var(--m-blue-ink, #2f5d9a)" stroke-width="3"/>
  <polygon points="220,136 209,141 217,149" fill="var(--m-blue-ink, #2f5d9a)"/>
  <circle cx="220" cy="136" r="3.5" fill="var(--m-blue-ink, #2f5d9a)"/>
  <text x="225" y="126" font-size="12" font-weight="700" fill="var(--m-blue-ink, #2f5d9a)">(3, 4)</text>
  <path d="M132 306 A40 40 0 0 0 116 274" fill="none" stroke="var(--m-green-ink, #336b40)" stroke-width="1.5"/>
  <text x="136" y="270" font-size="11" fill="var(--m-green-ink, #336b40)">theta = 53.13 deg</text>

  <line x1="314" y1="64" x2="314" y2="350" stroke="var(--m-panel-edge, #e4e1d4)" stroke-width="1"/>
  <text x="340" y="94" font-size="15" font-weight="700">v = Vector([3, 4])</text>
  <text x="340" y="128" font-size="12">v.components = [3, 4]</text>
  <text x="340" y="154" font-size="12">v.dim = 2</text>
  <text x="340" y="196" font-size="12">|v| = sqrt(3^2 + 4^2) = 5</text>
  <text x="340" y="230" font-size="12">theta = atan2(4, 3)</text>
  <text x="340" y="252" font-size="12">= 53.13 deg = 0.927 rad</text>
  <text x="340" y="294" font-size="12">v_hat = v / |v|</text>
  <text x="340" y="316" font-size="12">= [3/5, 4/5] = [0.6, 0.8]</text>
  <text x="340" y="350" font-size="11" fill="var(--m-ink-soft, #4a4a4a)">Same direction; length becomes 1.</text>
</svg>
`;

writeFileSync(output, svg, 'utf8');
