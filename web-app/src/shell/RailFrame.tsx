import type { ReactNode } from 'react';
import { ArchiveIcon } from '../icons';
import type { RailPromotion } from '../rail/promotion';

export interface RailFrameProps {
  instrument?: ReactNode;
  workflows?: ReactNode;
  library?: ReactNode;
  promoted?: RailPromotion | null;
}

export default function RailFrame({
  instrument,
  workflows,
  library,
  promoted = null,
}: RailFrameProps) {
  return (
    <aside className="rail" aria-label="Instrument">
      {promoted !== null && (
        <div className="rail__promoted">
          <div className="rail__head">
            <span className="section-label">{promoted.label}</span>
            <span className="section-note">{promoted.note}</span>
          </div>
          <div className="rail__body">{promoted.node}</div>
        </div>
      )}
      <div className="rail__head">
        <span className="section-label">INSTRUMENT</span>
      </div>
      <div className="rail__body">{instrument}</div>

      <div className="rail__lower">
        <div className="rail__head rail__head--lower">
          <span className="section-label">WORKFLOWS</span>
          <span className="section-note">each opens its own page</span>
        </div>
        <div className="rail__body rail__body--lower">{workflows}</div>

        <div className="rail__spacer" />

        <div className="rail__footer">
          {library ?? (
            <div className="rail__library" aria-disabled="true">
              <ArchiveIcon size={15} />
              <span className="rail__library-label">Runs &amp; bookmarks</span>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
