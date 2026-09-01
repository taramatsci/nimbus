import { openWorkflow, useAppSelector } from '../store';
import { ChevronRightIcon } from '../icons';
import { WORKFLOWS } from '../workflows/catalog';
import './rail.css';

export default function WorkflowLaunchers() {
  const wf = useAppSelector((s) => s.wf);
  const tab = useAppSelector((s) => s.tab);

  return (
    <>
      {WORKFLOWS.map(({ key, short, sub, Icon }) => {
        const on = tab === 'workflows' && wf === key;
        return (
          <button
            key={key}
            type="button"
            className={on ? 'launcher launcher--current' : 'launcher'}
            aria-current={on ? 'true' : undefined}
            onClick={() => openWorkflow(key)}
          >
            <Icon size={18} />
            <span className="launcher__text">
              <span className="launcher__name">{short}</span>
              <span className="launcher__sub">{sub}</span>
            </span>
            <ChevronRightIcon size={15} className="launcher__chev" />
          </button>
        );
      })}
    </>
  );
}
