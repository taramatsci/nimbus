import { useId, type ReactNode } from 'react';

export interface SettingsGroupProps {
  title?: string;
  children: ReactNode;
}

export function SettingsGroup({ title, children }: SettingsGroupProps) {
  return (
    <section className="wiz-group">
      {title ? <div className="section-label section-label--tight">{title}</div> : null}
      {children}
    </section>
  );
}

export interface SettingsRowProps {
  label?: ReactNode;
  htmlFor?: string;
  labelId?: string;
  children: ReactNode;
}

export function SettingsRow({ label, htmlFor, labelId, children }: SettingsRowProps) {
  return (
    <div className="wiz-row">
      {label ? (
        htmlFor ? (
          <label className="wiz-row__label" id={labelId} htmlFor={htmlFor}>
            {label}
          </label>
        ) : (
          <span className="wiz-row__label" id={labelId}>
            {label}
          </span>
        )
      ) : null}
      <div className="wiz-row__control">{children}</div>
    </div>
  );
}

export interface SettingsNoteProps {
  tone?: 'default' | 'good' | 'warn';
  children: ReactNode;
}

export function SettingsNote({ tone = 'default', children }: SettingsNoteProps) {
  return (
    <p className="wiz-note-text" data-tone={tone}>
      {children}
    </p>
  );
}

export interface StepperRowProps {
  label: string;
  value: ReactNode;
  onDecrement: () => void;
  onIncrement: () => void;
  decrementDisabled?: boolean;
  incrementDisabled?: boolean;
  disabled?: boolean;
  decrementLabel?: string;
  incrementLabel?: string;
}

export function StepperRow({
  label,
  value,
  onDecrement,
  onIncrement,
  decrementDisabled,
  incrementDisabled,
  disabled,
  decrementLabel,
  incrementLabel,
}: StepperRowProps) {
  const labelId = useId();
  return (
    <SettingsRow label={label} labelId={labelId}>
      <div
        className={disabled ? 'stepper stepper--sm stepper--disabled' : 'stepper stepper--sm'}
        role="group"
        aria-labelledby={labelId}
      >
        <button
          type="button"
          className="stepper__btn"
          onClick={onDecrement}
          disabled={disabled || decrementDisabled}
          aria-label={decrementLabel ?? `Decrease ${label}`}
        >
          −
        </button>
        <div className="stepper__value">{value}</div>
        <button
          type="button"
          className="stepper__btn"
          onClick={onIncrement}
          disabled={disabled || incrementDisabled}
          aria-label={incrementLabel ?? `Increase ${label}`}
        >
          +
        </button>
      </div>
    </SettingsRow>
  );
}

export interface ToggleRowProps {
  label: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
}

export function ToggleRow({ label, checked, onChange, disabled }: ToggleRowProps) {
  return (
    <div className="wiz-row wiz-row--toggle">
      <span className="wiz-row__label wiz-row__label--wide">{label}</span>
      <button
        type="button"
        className="wiz-toggle"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        onClick={() => onChange(!checked)}
      >
        <span className="wiz-toggle__knob" />
      </button>
    </div>
  );
}

export interface RadioCardOption<T extends string> {
  value: T;
  label: string;
  description?: string;
  disabled?: boolean;
  badge?: string;
}

export interface RadioCardGroupProps<T extends string> {
  name: string;
  value: T;
  options: RadioCardOption<T>[];
  onChange: (next: T) => void;
  legend?: string;
}

export function RadioCardGroup<T extends string>({
  name,
  value,
  options,
  onChange,
  legend,
}: RadioCardGroupProps<T>) {
  return (
    <div className="wiz-radios" role="radiogroup" aria-label={legend ?? name}>
      {options.map((opt) => {
        const id = `${name}-${opt.value}`;
        const on = opt.value === value;
        return (
          <label key={opt.value} className="wiz-radio" data-on={on} data-disabled={!!opt.disabled} htmlFor={id}>
            <input
              id={id}
              className="wiz-radio__input"
              type="radio"
              name={name}
              value={opt.value}
              checked={on}
              disabled={opt.disabled}
              onChange={() => onChange(opt.value)}
            />
            <span className="wiz-radio__dot" aria-hidden />
            <span className="wiz-radio__body">
              <span className="wiz-radio__label">
                {opt.label}
                {opt.badge ? <span className="wiz-radio__badge">{opt.badge}</span> : null}
              </span>
              {opt.description ? <span className="wiz-radio__desc">{opt.description}</span> : null}
            </span>
          </label>
        );
      })}
    </div>
  );
}
