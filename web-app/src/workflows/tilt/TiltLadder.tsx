export function formatAngle(deg: number): string {
  if (!Number.isFinite(deg)) return '—';
  const value = Math.round(Math.abs(deg) * 1000) / 1000;
  const sign = deg < 0 ? '−' : '+';
  const text = Number.isInteger(value * 10) ? value.toFixed(1) : String(value);
  return `${sign}${text}°`;
}

export interface TiltLadderProps {
  angles: number[];
  anchors: number[];
  label: string;
}

const W = 420;
const H = 150;
const PAD = 26;
const BASE_Y = 92;

export function TiltLadder({ angles, anchors, label }: TiltLadderProps) {
  const low = angles.length > 0 ? Math.min(...angles) : -1;
  const high = angles.length > 0 ? Math.max(...angles) : 1;
  const span = high - low || 1;
  const x = (deg: number) => PAD + ((deg - low) / span) * (W - 2 * PAD);
  const anchorSet = new Set(anchors.map((a) => Math.round(a * 10)));
  const first = angles.length > 0 ? angles[0] : null;
  const last = angles.length > 0 ? angles[angles.length - 1] : null;

  return (
    <div className="tilt-ladder">
      <svg
        className="tilt-ladder__svg"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={
          angles.length === 0
            ? 'No angles in this range yet'
            : `Tilt ladder, ${angles.length} angles from ${formatAngle(first ?? 0)} to ${formatAngle(last ?? 0)}`
        }
      >
        <line
          className="tilt-ladder__axis"
          x1={PAD - 8}
          y1={BASE_Y}
          x2={W - PAD + 8}
          y2={BASE_Y}
        />
        {angles.map((deg, i) => {
          const anchored = anchorSet.has(Math.round(deg * 10));
          return (
            <line
              key={`${deg}-${i}`}
              className="tilt-ladder__tick"
              data-anchor={anchored}
              x1={x(deg)}
              y1={anchored ? BASE_Y - 42 : BASE_Y - 24}
              x2={x(deg)}
              y2={BASE_Y}
            />
          );
        })}
        {anchors.map((deg, i) => (
          <circle
            key={`anchor-${deg}-${i}`}
            className="tilt-ladder__anchor"
            cx={x(deg)}
            cy={BASE_Y - 46}
            r={3.5}
          />
        ))}
        {first !== null && (
          <text className="tilt-ladder__end" x={PAD} y={BASE_Y + 22} textAnchor="middle">
            {formatAngle(first)}
          </text>
        )}
        {last !== null && (
          <text className="tilt-ladder__end" x={W - PAD} y={BASE_Y + 22} textAnchor="middle">
            {formatAngle(last)}
          </text>
        )}
        <text className="tilt-ladder__count" x={W / 2} y={BASE_Y + 44} textAnchor="middle">
          {label}
        </text>
      </svg>
    </div>
  );
}
