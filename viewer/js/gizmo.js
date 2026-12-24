// Corner axis gizmo: an SVG drawing of the world axes; clicking an end looks from that side.

const SVG = 'http://www.w3.org/2000/svg';
const REACH = 34;
const COLORS = ['#d94f5c', '#4d9a38', '#2f76c9'];

function element(name, attributes, text = '') {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.textContent = text;
  return node;
}

export class AxisGizmo {
  constructor(svg, pick) {
    this.svg = svg;
    this.arms = [0, 1, 2].flatMap((axis) => [1, -1].map((sign) => {
      const direction = [0, 0, 0];
      direction[axis] = sign;
      const group = element('g', { role: 'button', 'aria-label': `View from ${sign > 0 ? '+' : '-'}${'XYZ'[axis]}` });
      const line = element('line', { stroke: COLORS[axis], 'stroke-width': sign > 0 ? 2 : 0 });
      const ball = element('circle', { r: sign > 0 ? 9 : 6, fill: sign > 0 ? COLORS[axis] : '#ffffff', stroke: COLORS[axis], 'stroke-width': 1.5 });
      const label = element('text', {}, sign > 0 ? 'XYZ'[axis] : '');
      group.append(line, ball, label);
      group.addEventListener('click', () => pick(direction));
      svg.append(group);
      return { direction, group, line, ball, label, depth: 0 };
    }));
  }

  draw(W) {
    for (const arm of this.arms) {
      const [x, y, z] = [0, 3, 6].map((r) => W[r] * arm.direction[0] + W[r + 1] * arm.direction[1] + W[r + 2] * arm.direction[2]);
      arm.depth = z;
      arm.line.setAttribute('x2', x * REACH);
      arm.line.setAttribute('y2', y * REACH);
      for (const [node, px, py] of [[arm.ball, 'cx', 'cy'], [arm.label, 'x', 'y']]) {
        node.setAttribute(px, x * REACH);
        node.setAttribute(py, y * REACH);
      }
    }
    const order = [...this.arms].sort((a, b) => b.depth - a.depth);
    if (order.some((arm, k) => arm !== this.arms[k])) {
      this.arms = order;
      this.svg.append(...order.map((arm) => arm.group));
    }
  }
}
