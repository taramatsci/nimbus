import type { ReactNode } from 'react';
import DrivePanel from './DrivePanel';
import { roiAwaiting, useEds } from '../eds';
import { useTeachReview } from '../workflows/run/review';

export interface RailPromotion {
  label: string;
  note: string;
  node: ReactNode;
}

export function useRailPromotion(): RailPromotion | null {
  const { awaiting } = useTeachReview();
  const eds = useEds();

  if (awaiting !== null) {
    return {
      label: 'NEEDS YOU',
      note: `anchor ${awaiting.i} of ${awaiting.n}`,
      node: <DrivePanel />,
    };
  }

  if (roiAwaiting(eds) && eds.roiRun !== null) {
    return {
      label: 'NEEDS YOU',
      note: `point ${eds.roiRun.i} of ${eds.roiRun.n} · magnify at the scope`,
      node: <DrivePanel />,
    };
  }

  return null;
}
