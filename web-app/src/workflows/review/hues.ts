export type Rgb = [number, number, number];

const NAMED: Record<string, Rgb> = {
  Ti: [232, 93, 93],
  Sr: [95, 217, 138],
  O: [92, 168, 245],
};

const RAMP: Rgb[] = [
  [232, 176, 74],
  [196, 130, 240],
  [86, 214, 214],
  [240, 130, 176],
  [150, 214, 86],
  [130, 156, 246],
  [236, 148, 96],
  [176, 206, 120],
];

export function assignHues(elements: string[]): Map<string, Rgb> {
  const out = new Map<string, Rgb>();
  let next = 0;
  for (const element of elements) {
    const named = NAMED[element];
    if (named !== undefined) {
      out.set(element, named);
      continue;
    }
    out.set(element, RAMP[next % RAMP.length]);
    next += 1;
  }
  return out;
}

export function cssRgb(rgb: Rgb): string {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}
