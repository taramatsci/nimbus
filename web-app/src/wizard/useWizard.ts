import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { WizardNav, WizardStep } from './types';

// Where does the operator land when the step they were on disappears? Find
// where that id sat in the previous render's list and take the nearest
// surviving neighbour, preferring backwards — losing a step should never
// throw the operator forward past settings they have not seen.
export function resolveStepIndex(
  steps: readonly WizardStep[],
  currentId: string,
  previousIds: readonly string[],
): number {
  if (steps.length === 0) return -1;
  const direct = steps.findIndex((s) => s.id === currentId);
  if (direct >= 0) return direct;
  const was = previousIds.indexOf(currentId);
  if (was >= 0) {
    for (let i = was - 1; i >= 0; i -= 1) {
      const back = steps.findIndex((s) => s.id === previousIds[i]);
      if (back >= 0) return back;
    }
    for (let i = was + 1; i < previousIds.length; i += 1) {
      const forward = steps.findIndex((s) => s.id === previousIds[i]);
      if (forward >= 0) return forward;
    }
  }
  return 0;
}

export interface UseWizardOptions {
  initialStepId?: string;
}

export function useWizard(steps: WizardStep[], options?: UseWizardOptions): WizardNav {
  const [currentId, setCurrentId] = useState(() => options?.initialStepId ?? steps[0]?.id ?? '');
  const previousIdsRef = useRef<string[]>(steps.map((s) => s.id));

  const ids = useMemo(() => steps.map((s) => s.id), [steps]);
  const index = resolveStepIndex(steps, currentId, previousIdsRef.current);
  const step = index >= 0 ? steps[index] : undefined;
  const resolvedId = step ? step.id : '';

  useEffect(() => {
    previousIdsRef.current = ids;
    if (resolvedId && resolvedId !== currentId) setCurrentId(resolvedId);
  }, [ids, resolvedId, currentId]);

  const gateReason = step && step.gate ? step.gate() : null;

  // A step with onNext cannot be jumped over by chip: its side effect (a
  // teach model recorded, a survey accepted) only runs from the Next button,
  // and skipping it would leave the workflow runnable on state that was never
  // produced. Backwards is always free.
  const reachReason = useCallback(
    (id: string) => {
      const target = steps.findIndex((s) => s.id === id);
      if (target < 0) return 'that step is not part of this workflow';
      if (target <= index) return null;
      for (let i = index; i < target; i += 1) {
        const blocked = steps[i].gate ? steps[i].gate!() : null;
        if (blocked) return blocked;
        if (steps[i].onNext) return 'complete earlier steps first';
      }
      return null;
    },
    [steps, index],
  );

  const canGoTo = useCallback((id: string) => reachReason(id) === null, [reachReason]);

  const goTo = useCallback(
    (id: string) => {
      if (reachReason(id) === null) setCurrentId(id);
    },
    [reachReason],
  );

  const next = useCallback(() => {
    if (index < 0 || index >= steps.length - 1) return;
    const blocked = steps[index].gate ? steps[index].gate!() : null;
    if (blocked) return;
    const advance = steps[index].onNext ? steps[index].onNext!() : undefined;
    if (advance === false) return;
    setCurrentId(steps[index + 1].id);
  }, [steps, index]);

  const back = useCallback(() => {
    if (index > 0) setCurrentId(steps[index - 1].id);
  }, [steps, index]);

  return useMemo(
    () => ({
      steps,
      step,
      index,
      count: steps.length,
      isFirst: index <= 0,
      isLast: steps.length > 0 && index === steps.length - 1,
      gateReason,
      goTo,
      canGoTo,
      reachReason,
      next,
      back,
    }),
    [steps, step, index, gateReason, goTo, canGoTo, reachReason, next, back],
  );
}
