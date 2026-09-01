const PARAMETER_PATHS: string[][] = [
  ['parameters'],
  ['acquisition', 'parameters'],
  ['snapshot', 'parameters'],
  ['metadata', 'parameters'],
  ['acquisition_metadata', 'parameters'],
];

function dig(root: Record<string, unknown>, path: string[]): unknown {
  let node: unknown = root;
  for (const key of path) {
    if (node === null || typeof node !== 'object') return undefined;
    node = (node as Record<string, unknown>)[key];
  }
  return node;
}

export interface ManifestParameters {
  path: string;
  rows: Array<[string, string]>;
}

function scalar(value: unknown): string | null {
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (Array.isArray(value) && value.length <= 8 && value.every((v) => typeof v !== 'object')) {
    return value.map((v) => String(v)).join(', ');
  }
  return null;
}

export function manifestParameters(
  manifest: Record<string, unknown> | null,
): ManifestParameters | null {
  if (manifest === null) return null;
  for (const path of PARAMETER_PATHS) {
    const found = dig(manifest, path);
    if (found === null || typeof found !== 'object' || Array.isArray(found)) continue;
    const rows: Array<[string, string]> = [];
    for (const [key, value] of Object.entries(found as Record<string, unknown>)) {
      const shown = scalar(value);
      if (shown !== null) rows.push([key, shown]);
    }
    if (rows.length > 0) return { path: path.join('.'), rows };
  }
  return null;
}
