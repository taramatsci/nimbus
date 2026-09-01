import { useMemo, useState } from 'react';
import { EstimateCard } from './EstimateCard';
import {
  RadioCardGroup,
  SettingsGroup,
  SettingsNote,
  StepperRow,
  ToggleRow,
} from './Settings';
import type { WizardStep } from './types';
import { useWizard } from './useWizard';
import { WizardShell } from './WizardShell';

type DemoAutofocus = 'variance' | 'bayes' | 'off';

export interface WizardDemoState {
  from: number;
  to: number;
  step: number;
  predict: boolean;
  correct: boolean;
  taught: boolean;
  autofocus: DemoAutofocus;
  note: string;
}

const INITIAL: WizardDemoState = {
  from: -60,
  to: 60,
  step: 3,
  predict: false,
  correct: true,
  taught: false,
  autofocus: 'variance',
  note: '',
};

function angleCount(s: WizardDemoState) {
  if (s.step <= 0 || s.to <= s.from) return 0;
  return Math.floor((s.to - s.from) / s.step) + 1;
}

function mmss(seconds: number) {
  const m = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return m > 0 ? `${m} m ${rest} s` : `${rest} s`;
}

function deg(v: number) {
  const sign = v < 0 ? '−' : v > 0 ? '+' : '';
  return `${sign}${Math.abs(v).toFixed(1)}°`;
}

export interface WizardDemoProps {
  onRun?: (state: WizardDemoState) => void;
  onExit?: () => void;
  initialState?: Partial<WizardDemoState>;
}

export function WizardDemo({ onRun, onExit, initialState }: WizardDemoProps) {
  const [state, setState] = useState<WizardDemoState>({ ...INITIAL, ...initialState });
  const patch = (next: Partial<WizardDemoState>) => setState((s) => ({ ...s, ...next }));

  const angles = angleCount(state);
  const perStep = 8 + (state.predict ? 2 : 0) + (state.autofocus === 'off' ? 0 : 34) + (state.correct ? 6 : 0) + 3;

  const steps = useMemo<WizardStep[]>(() => {
    const range: WizardStep = {
      id: 'range',
      title: 'Range & frame',
      gate: () => (angles < 2 ? 'the range has to cover at least two angles' : null),
      render: () => (
        <SettingsGroup title="Range">
          <StepperRow
            label="From"
            value={deg(state.from)}
            onDecrement={() => patch({ from: Math.max(-80, state.from - 5) })}
            onIncrement={() => patch({ from: Math.min(state.to - 5, state.from + 5) })}
          />
          <StepperRow
            label="To"
            value={deg(state.to)}
            onDecrement={() => patch({ to: Math.max(state.from + 5, state.to - 5) })}
            onIncrement={() => patch({ to: Math.min(80, state.to + 5) })}
          />
          <StepperRow
            label="Step"
            value={`${state.step.toFixed(1)}°`}
            onDecrement={() => patch({ step: Math.max(1, state.step - 1) })}
            onIncrement={() => patch({ step: Math.min(10, state.step + 1) })}
          />
          <SettingsNote>{`${angles} angles · one saved frame at each.`}</SettingsNote>
        </SettingsGroup>
      ),
    };

    const centred: WizardStep = {
      id: 'centred',
      title: 'Keep centred',
      render: () => (
        <SettingsGroup title="Keep the feature centred">
          <ToggleRow
            label="Predict — move the stage to taught positions"
            checked={state.predict}
            onChange={(on) => patch({ predict: on, taught: false })}
          />
          <SettingsNote>
            {state.predict
              ? 'A teach pass has been added to the steps: you walk 7 tilts once and centre the feature by hand at each.'
              : 'Without prediction there is no teach pass, and correction has to do all the work.'}
          </SettingsNote>
          <ToggleRow
            label="Correct — null the residual with beam shift"
            checked={state.correct}
            onChange={(on) => patch({ correct: on })}
          />
        </SettingsGroup>
      ),
    };

    const autofocus: WizardStep = {
      id: 'autofocus',
      title: 'Autofocus',
      render: () => (
        <SettingsGroup title="Autofocus method">
          <RadioCardGroup<DemoAutofocus>
            name="demo-autofocus"
            legend="Autofocus method"
            value={state.autofocus}
            onChange={(next) => patch({ autofocus: next })}
            options={[
              {
                value: 'variance',
                label: 'Two-stage variance',
                description: 'Coarse comb then a fine comb around the best score. 26 probes per step.',
              },
              {
                value: 'bayes',
                label: 'Bayesian optimisation',
                description: 'Model-guided search with UCB acquisition and early stop.',
              },
              {
                value: 'off',
                label: 'Off',
                description: 'Focus is left alone. Use with the taught defocus from the teach pass.',
              },
            ]}
          />
        </SettingsGroup>
      ),
    };

    const teach: WizardStep = {
      id: 'teach',
      title: 'Teach pass',
      nextLabel: state.taught ? undefined : 'Start teach pass',
      footerNote: state.taught ? 'model taught' : 'needs you at the scope for about 6 minutes',
      onNext: () => {
        if (state.taught) return true;
        patch({ taught: true });
        return false;
      },
      render: () => (
        <SettingsGroup title="Teach pass">
          <SettingsNote>
            You will visit 7 tilts spread across the range. At each one the stage tilts, settles and
            waits while you recentre the feature by eye and focus it.
          </SettingsNote>
          <SettingsNote tone={state.taught ? 'good' : 'default'}>
            {state.taught ? '✓ Model taught · 7 samples recorded' : 'No model for this holder yet.'}
          </SettingsNote>
        </SettingsGroup>
      ),
    };

    const review: WizardStep = {
      id: 'review',
      title: 'Review & run',
      footerNote: 'the workflow takes the pen when you run it',
      render: () => (
        <SettingsGroup title="Summary">
          <SettingsNote>{`${angles} angles from ${deg(state.from)} to ${deg(state.to)}`}</SettingsNote>
          <SettingsNote>
            {`Centring · ${state.predict ? 'predict' : 'no predict'} + ${state.correct ? 'correct' : 'no correct'}`}
          </SettingsNote>
          <SettingsNote>{`Autofocus · ${state.autofocus}`}</SettingsNote>
        </SettingsGroup>
      ),
    };

    return [range, centred, autofocus, ...(state.predict ? [teach] : []), review];
  }, [state, angles]);

  const nav = useWizard(steps);

  const estimate = (
    <EstimateCard
      rows={[{ label: `${angles} angles`, value: `${perStep} s each` }]}
      attended={{
        label: state.predict ? 'Your time · teach pass' : 'Your time',
        unpredictable: state.predict,
        value: state.predict ? undefined : 'none',
      }}
      unattended={{ label: 'Unattended · tilt series', value: mmss(angles * perStep) }}
      total={{ label: 'Total', value: mmss(angles * perStep) }}
    />
  );

  return (
    <div className="wiz-demo" data-current-step={nav.step?.id ?? ''} data-step-count={nav.count}>
      <WizardShell
        nav={nav}
        workflowName="Tilt series (demo)"
        note={state.note}
        onNoteChange={(note) => patch({ note })}
        onExit={() => onExit?.()}
        onRun={() => onRun?.(state)}
        estimate={estimate}
        evidence={null}
      />
    </div>
  );
}
