export interface EstimateRow {
  label: string;
  value: string;
}

export interface EstimatePart {
  label: string;
  value?: string;
  unpredictable?: boolean;
}

export interface EstimateCardProps {
  rows?: EstimateRow[];
  attended: EstimatePart;
  unattended: EstimatePart;
  total?: EstimatePart;
  note?: string;
}

const UNPREDICTABLE = 'unpredictable';

const DEFAULT_UNPREDICTABLE_NOTE =
  'The attended half cannot be estimated end to end — those phases wait on you and never time out.';

function partValue(part: EstimatePart) {
  if (part.unpredictable) return part.value ?? UNPREDICTABLE;
  return part.value ?? '—';
}

export function EstimateCard({ rows, attended, unattended, total, note }: EstimateCardProps) {
  const unpredictable = !!attended.unpredictable;
  const footnote = note ?? (unpredictable ? DEFAULT_UNPREDICTABLE_NOTE : undefined);
  return (
    <div className="wiz-estimate" aria-label="Time estimate">
      {rows?.map((row) => (
        <div className="wiz-estimate__row" key={row.label}>
          <span className="wiz-estimate__label">{row.label}</span>
          <span className="mono wiz-estimate__value">{row.value}</span>
        </div>
      ))}
      <div className="wiz-estimate__row" data-unpredictable={unpredictable}>
        <span className="wiz-estimate__label">{attended.label}</span>
        <span className="mono wiz-estimate__value">{partValue(attended)}</span>
      </div>
      <div className="wiz-estimate__row">
        <span className="wiz-estimate__label">{unattended.label}</span>
        <span className="mono wiz-estimate__value">{partValue(unattended)}</span>
      </div>
      {total ? (
        <div className="wiz-estimate__row wiz-estimate__row--total" data-unpredictable={unpredictable}>
          <span className="wiz-estimate__label">{total.label}</span>
          <span className="mono wiz-estimate__value">{partValue(total)}</span>
        </div>
      ) : null}
      {footnote ? <p className="wiz-estimate__note">{footnote}</p> : null}
    </div>
  );
}
