import { SettingsRow } from '../../wizard';
import './shared.css';

export interface AbsentRowProps {
  label: string;
  value: string;
  why: string;
}

export function AbsentRow({ label, value, why }: AbsentRowProps) {
  return (
    <SettingsRow label={label}>
      <span className="wf-absent" title={why}>
        {value}
      </span>
    </SettingsRow>
  );
}
