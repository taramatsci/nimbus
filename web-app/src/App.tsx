import { useEffect } from 'react';
import TitleBar from './shell/TitleBar';
import StatusBar from './shell/StatusBar';
import RailFrame from './shell/RailFrame';
import { LiveTab, ReviewTab, WorkflowsTab } from './shell/tabs';
import Instrument from './rail/Instrument';
import WorkflowLaunchers from './rail/WorkflowLaunchers';
import Library from './rail/Library';
import LiveTools from './rail/LiveTools';
import { useRailPromotion } from './rail/promotion';
import ShortcutOverlay from './ShortcutOverlay';
import { installKeyboard } from './keyboard';
import { useAppSelector } from './store';
import './shell.css';

export default function App() {
  const tab = useAppSelector((s) => s.tab);
  const ambientKind = useAppSelector((s) => (s.pen && !s.penMine ? s.pen.kind : null));
  const promoted = useRailPromotion();
  useEffect(installKeyboard, []);

  const ambient = ambientKind ? `ambient ambient--${ambientKind}` : null;

  return (
    <div className="console">
      <TitleBar />
      <div className="console__body">
        <RailFrame
          promoted={promoted}
          instrument={<Instrument />}
          workflows={<WorkflowLaunchers />}
          library={<Library />}
        />
        {tab === 'live' && <LiveTab />}
        {tab === 'workflows' && <WorkflowsTab />}
        {tab === 'review' && <ReviewTab />}
        {tab === 'live' && <LiveTools />}
      </div>
      <StatusBar />
      {ambient && <div className={ambient} aria-hidden="true" />}
      <ShortcutOverlay />
    </div>
  );
}
