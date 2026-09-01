import type { ReactElement } from 'react';
import { GridIcon, SpectrumIcon, TiltIcon } from '../icons';
import type { IconProps } from '../icons';
import type { WorkflowKey } from '../store';

export interface WorkflowDef {
  key: WorkflowKey;
  name: string;
  short: string;
  sub: string;
  desc: string;
  Icon: (props: IconProps) => ReactElement;
  milestone: string | null;
}

export const WORKFLOWS: WorkflowDef[] = [
  {
    key: 'tilt',
    name: 'Tilt series',
    short: 'Tilt series',
    sub: 'tracked · teach and correct',
    desc:
      'Steps the stage through a tilt range, keeping the feature centred and ' +
      'refocusing at each step.',
    Icon: TiltIcon,
    milestone: null,
  },
  {
    key: 'point',
    name: 'Point EDS spectra',
    short: 'Point EDS',
    sub: 'detect or pick points',
    desc:
      'Parks the beam on each point in turn and collects a spectrum, with dwell ' +
      'and live time per point.',
    Icon: SpectrumIcon,
    milestone: null,
  },
  {
    key: 'roi',
    name: 'Multi-ROI 2D EDS maps',
    short: 'Multi-ROI maps',
    sub: 'confirm, then map unattended',
    desc:
      'Centres on each point, has you zoom in for a reference image, then maps ' +
      'every point unattended.',
    Icon: GridIcon,
    milestone: null,
  },
];

export function workflowDef(key: WorkflowKey): WorkflowDef {
  return WORKFLOWS.find((w) => w.key === key) ?? WORKFLOWS[0];
}
