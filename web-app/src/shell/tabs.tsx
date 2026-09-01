import AcquirePanel from '../live/AcquirePanel';
import WorkflowsHub from '../workflows/WorkflowsHub';
import ReviewPage from '../workflows/review/ReviewPage';
import Viewport from '../viewport/Viewport';
import { tabId, tabPanelId } from './TitleBar';

export function LiveTab() {
  return (
    <div
      className="live"
      role="tabpanel"
      id={tabPanelId('live')}
      aria-labelledby={tabId('live')}
    >
      <div className="live__stage">
        <Viewport />
      </div>
      <aside className="task-panel" aria-label="Acquire">
        <div className="task-panel__head">
          <span className="section-label">ACQUIRE</span>
        </div>
        <AcquirePanel />
      </aside>
    </div>
  );
}

export function WorkflowsTab() {
  return (
    <div
      className="workflows-tab"
      role="tabpanel"
      id={tabPanelId('workflows')}
      aria-labelledby={tabId('workflows')}
      tabIndex={0}
    >
      <WorkflowsHub />
    </div>
  );
}

export function ReviewTab() {
  return (
    <div
      className="review-tab"
      role="tabpanel"
      id={tabPanelId('review')}
      aria-labelledby={tabId('review')}
      tabIndex={0}
    >
      <ReviewPage />
    </div>
  );
}
