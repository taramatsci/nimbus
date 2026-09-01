import type { KeyboardEvent as ReactKeyboardEvent } from 'react';

// Tab is cycled inside overlays that cover scope controls: focus escaping the
// scrim would let the operator drive the microscope through a surface they
// cannot see. Shared by the confirm modal and the audit drawer.
const FOCUSABLE = 'button:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function trapTab(root: HTMLElement | null, ev: ReactKeyboardEvent): void {
  if (ev.key !== 'Tab') return;
  if (!root) return;
  const items = Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE));
  if (items.length === 0) return;
  const first = items[0];
  const last = items[items.length - 1];
  const active = document.activeElement;
  const outside = !root.contains(active);
  if (ev.shiftKey && (active === first || outside)) {
    ev.preventDefault();
    last.focus();
  } else if (!ev.shiftKey && (active === last || outside)) {
    ev.preventDefault();
    first.focus();
  }
}
