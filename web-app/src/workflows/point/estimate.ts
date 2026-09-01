export interface PointEstimateInput {
  points: number;
  dwellS: number;
}

export interface PointEstimate {
  perPointSeconds: number;
  collectSeconds: number;
}

/**
 * The companion's own model of a point study, and nothing more.
 *
 * `attend()` prices the run as `eds_dwell_s × points` and leashes it on that
 * figure; the browser has no measurement of anything else, so it quotes the
 * same number rather than inventing a per-point overhead it cannot defend. The
 * detector session the spectrometer opens and closes around each point is real
 * time this does not count, which is why the card says the run goes long.
 */
export function estimatePoint(input: PointEstimateInput): PointEstimate {
  return {
    perPointSeconds: input.dwellS,
    collectSeconds: input.dwellS * input.points,
  };
}

export interface OrderablePoint {
  id: number;
  x: number;
  y: number;
}

export function pathLengthPx(points: OrderablePoint[]): number {
  let total = 0;
  for (let i = 1; i < points.length; i += 1) {
    total += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
  }
  return total;
}

/**
 * Nearest-neighbour over survey pixels, starting from the point that is first now.
 *
 * This shortens the *pixel* path, which is the stage path only to the extent
 * that the survey's pixels map linearly onto the stage — good enough to stop a
 * queue zig-zagging across the field, and not an optimum: nearest-neighbour is
 * a greedy heuristic and can be beaten. The first point is left where it is so
 * the reorder is a rearrangement of a plan somebody made, not a new one.
 */
export function nearestNeighbourOrder(points: OrderablePoint[]): number[] {
  if (points.length < 3) return points.map((p) => p.id);
  const remaining = points.slice(1);
  const order = [points[0]];
  while (remaining.length > 0) {
    const from = order[order.length - 1];
    let bestAt = 0;
    let bestD = Infinity;
    for (let i = 0; i < remaining.length; i += 1) {
      const d = Math.hypot(remaining[i].x - from.x, remaining[i].y - from.y);
      if (d < bestD) {
        bestD = d;
        bestAt = i;
      }
    }
    order.push(remaining.splice(bestAt, 1)[0]);
  }
  return order.map((p) => p.id);
}
