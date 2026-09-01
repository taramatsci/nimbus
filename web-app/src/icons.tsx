import type { ReactNode } from 'react';

export interface IconProps {
  size?: number;
  className?: string;
  label?: string;
}

function a11y(label: string | undefined) {
  return label ? { role: 'img' as const, 'aria-label': label } : { 'aria-hidden': true as const };
}

function Stroke({
  size = 15,
  className,
  label,
  width = 1.8,
  children,
}: IconProps & { width?: number; children: ReactNode }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={width}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      focusable="false"
      {...a11y(label)}
    >
      {children}
    </svg>
  );
}

function Solid({ size = 15, className, label, children }: IconProps & { children: ReactNode }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="currentColor"
      className={className}
      focusable="false"
      {...a11y(label)}
    >
      {children}
    </svg>
  );
}

export function PenIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M16.5 3.9a2.3 2.3 0 0 1 3.6 2.9L8.4 18.5l-4.4 1.5 1.5-4.4Z" />
      <path d="m14.8 5.6 3.6 3.6" />
    </Stroke>
  );
}

export function LockIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <rect x="4.5" y="10.5" width="15" height="9.5" rx="2.4" />
      <path d="M8 10.5V7.6a4 4 0 0 1 8 0v2.9" />
    </Stroke>
  );
}

export function GridIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.4" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.4" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.4" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.4" />
    </Stroke>
  );
}

export function SpectrumIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M2.5 19h3l2-9 2.5 13 3-17 2.5 13 2-6h3.5" />
    </Stroke>
  );
}

export function TiltIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M3 17.5 21 6.5" />
      <path d="M3 17.5h6" />
      <path d="M21 6.5v6" />
    </Stroke>
  );
}

export function CheckIcon(p: IconProps) {
  return (
    <Stroke {...p} width={2.2}>
      <path d="m4.5 12.5 5 5 10-11" />
    </Stroke>
  );
}

export function PlayIcon(p: IconProps) {
  return (
    <Solid {...p}>
      <path d="M6 3.5 20 12 6 20.5Z" />
    </Solid>
  );
}

export function StopIcon(p: IconProps) {
  return (
    <Solid {...p}>
      <rect x="5" y="5" width="14" height="14" rx="2" />
    </Solid>
  );
}

export function BlankIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M12 2.5v6" />
      <path d="M8 8.5h8l-4 6Z" />
      <path d="M4 18.5h16" />
    </Stroke>
  );
}

export function ChevronRightIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="m9.5 6 6 6-6 6" />
    </Stroke>
  );
}

export function ChevronLeftIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="m14.5 6-6 6 6 6" />
    </Stroke>
  );
}

export function ChevronDownIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="m6 9.5 6 6 6-6" />
    </Stroke>
  );
}

export function ChevronUpIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="m6 14.5 6-6 6 6" />
    </Stroke>
  );
}

export function ArrowLeftIcon(p: IconProps) {
  return (
    <Stroke {...p} width={2}>
      <path d="M19 12H5.5M11.5 6 5.5 12l6 6" />
    </Stroke>
  );
}

export function ArrowRightIcon(p: IconProps) {
  return (
    <Stroke {...p} width={2}>
      <path d="M5 12h13.5M12.5 6l6 6-6 6" />
    </Stroke>
  );
}

export function ArrowUpIcon(p: IconProps) {
  return (
    <Stroke {...p} width={2}>
      <path d="M12 19V5.5M6 11.5 12 5.5l6 6" />
    </Stroke>
  );
}

export function ArrowDownIcon(p: IconProps) {
  return (
    <Stroke {...p} width={2}>
      <path d="M12 5v13.5M6 12.5l6 6 6-6" />
    </Stroke>
  );
}

export function AlertIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M12 3.5 21.5 20h-19Z" />
      <path d="M12 9.5v4.5M12 17h.01" />
    </Stroke>
  );
}

export function ArchiveIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <rect x="3" y="4" width="18" height="4.5" rx="1.4" />
      <path d="M5 8.5V20h14V8.5" />
      <path d="M10 12.5h4" />
    </Stroke>
  );
}

export function CenterIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <circle cx="12" cy="12" r="6.5" />
      <path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3" />
    </Stroke>
  );
}

export function EyeIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M1.8 12S5.5 5.5 12 5.5 22.2 12 22.2 12 18.5 18.5 12 18.5 1.8 12 1.8 12Z" />
      <circle cx="12" cy="12" r="3" />
    </Stroke>
  );
}

export function ListIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="M9 6.5h11" />
      <path d="M9 12h11" />
      <path d="M9 17.5h11" />
      <path d="M4.5 6.5h.01" />
      <path d="M4.5 12h.01" />
      <path d="M4.5 17.5h.01" />
    </Stroke>
  );
}

export function CloseIcon(p: IconProps) {
  return (
    <Stroke {...p}>
      <path d="m6.5 6.5 11 11M17.5 6.5l-11 11" />
    </Stroke>
  );
}
