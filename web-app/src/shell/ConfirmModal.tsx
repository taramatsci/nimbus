import { useEffect, useId, useRef, type ReactNode, type RefObject } from 'react';
import { setModalOpen } from '../keyboard';
import { trapTab } from './focusTrap';

export interface ConfirmModalProps {
  title: string;
  children: ReactNode;
  cancelLabel: string;
  confirmLabel: string;
  confirmClass?: string;
  busy?: boolean;
  fallbackFocus?: RefObject<HTMLElement | null>;
  onCancel: () => void;
  onConfirm: () => void;
}

export default function ConfirmModal({
  title,
  children,
  cancelLabel,
  confirmLabel,
  confirmClass = 'btn btn--danger btn--danger-solid btn--md',
  busy = false,
  fallbackFocus,
  onCancel,
  onConfirm,
}: ConfirmModalProps) {
  const dialog = useRef<HTMLDivElement | null>(null);
  const cancel = useRef<HTMLButtonElement | null>(null);
  const fallback = useRef(fallbackFocus);
  fallback.current = fallbackFocus;
  const titleId = useId();

  useEffect(() => {
    setModalOpen(true);
    const restore = document.activeElement as HTMLElement | null;
    cancel.current?.focus();
    return () => {
      setModalOpen(false);
      if (restore?.isConnected) restore.focus?.();
      const landed = document.activeElement;
      if (landed === null || landed === document.body) {
        fallback.current?.current?.focus?.();
      }
    };
  }, []);

  function onKeyDown(ev: React.KeyboardEvent): void {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      onCancel();
      return;
    }
    // Tab is trapped inside the dialog: if focus escaped the scrim, the
    // operator could drive the scope through a decision they haven't made.
    trapTab(dialog.current, ev);
  }

  return (
    <div className="scrim" role="presentation" onClick={onCancel} onKeyDown={onKeyDown}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={dialog}
        onClick={(ev) => ev.stopPropagation()}
      >
        <h2 className="modal__title" id={titleId}>
          {title}
        </h2>
        {children}
        <div className="modal__actions">
          <button type="button" className="btn btn--ghost btn--md" ref={cancel} onClick={onCancel}>
            {cancelLabel}
          </button>
          <button type="button" className={confirmClass} disabled={busy} onClick={onConfirm}>
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
