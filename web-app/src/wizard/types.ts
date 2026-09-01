import type { ReactNode } from 'react';

/**
 * One wizard step. The list is rebuilt by the workflow on every render, so a
 * settings change can insert or remove steps; navigation keeps its place by
 * `id`, never by index.
 *
 * Contracts the types cannot express: `render`/`evidence` are called inside
 * WizardShell's render, so they must not call hooks — keep hooks in the
 * workflow component and close over the values. `gate` runs once for the
 * current step and once per forward chip per render, so it must be cheap and
 * side-effect free. `onNext` is the one place a step may have a side effect —
 * and because chips never cross a step with `onNext` (see `reachReason`), the
 * effect is guaranteed to have run before any later step is reached.
 */
export interface WizardStep {
  id: string;
  title: string;
  gate?: () => string | null;
  render: () => ReactNode;
  evidence?: () => ReactNode;
  nextLabel?: string;
  footerNote?: string;
  onNext?: () => boolean | void;
  hideScopeNotice?: boolean;
}

export interface WizardNav {
  steps: WizardStep[];
  step: WizardStep | undefined;
  index: number;
  count: number;
  isFirst: boolean;
  isLast: boolean;
  gateReason: string | null;
  goTo: (id: string) => void;
  canGoTo: (id: string) => boolean;
  reachReason: (id: string) => string | null;
  next: () => void;
  back: () => void;
}
