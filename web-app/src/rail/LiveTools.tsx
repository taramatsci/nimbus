import { useState } from 'react';
import DrivePanel from './DrivePanel';
import WindowPanel from './WindowPanel';
import { CenterIcon, EyeIcon } from '../icons';
import './rail.css';

type Tool = 'drive' | 'window';

// A dock anchored over the stage from outside the viewport component — the
// viewport files are owned by the rendering pipeline and the flyouts must not
// couple to them. One tool at a time: both float over the same corner of the
// image, and stacking them would hide the pixels being windowed or driven to.
export default function LiveTools() {
  const [tool, setTool] = useState<Tool | null>(null);

  const pick = (next: Tool) => setTool((v) => (v === next ? null : next));

  return (
    <div className="livetools">
      <div className="livetools__bar" role="group" aria-label="Viewport tools">
        <button
          type="button"
          className="livetools__tab"
          aria-pressed={tool === 'drive'}
          title="Stage, Z, defocus and beam shift"
          onClick={() => pick('drive')}
        >
          <CenterIcon size={14} />
          Drive
        </button>
        <button
          type="button"
          className="livetools__tab"
          aria-pressed={tool === 'window'}
          title="Black / white / gamma and the frame histogram"
          onClick={() => pick('window')}
        >
          <EyeIcon size={14} />
          Windowing
        </button>
      </div>

      {tool !== null && (
        <div className="livetools__dock">
          {tool === 'drive' ? <DrivePanel /> : <WindowPanel />}
        </div>
      )}
    </div>
  );
}
