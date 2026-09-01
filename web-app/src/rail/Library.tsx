import { useEffect, useRef, useState } from 'react';
import { useAppState, type Bookmark } from '../store';
import {
  BOOKMARKS_ABSENT,
  deleteBookmark,
  fetchBookmarks,
  renameBookmark,
  restoreBookmark,
  saveBookmark,
} from '../api';
import { gateReason, gateTooltip } from '../drive';
import { ArchiveIcon, ChevronDownIcon, ChevronRightIcon } from '../icons';
import './rail.css';

/**
 * The ROI library: places on the sample worth coming back to.
 *
 * A card is a stage pose with the frame that was on screen when it was saved,
 * which is what makes the library usable at all — at 40 kx one set of
 * coordinates looks exactly like another, and the thumbnail is the only thing
 * an operator actually recognises.
 *
 * Clicking a card drives the microscope. That single fact shapes the whole
 * panel: restore sits behind the same movement gate as the drive pad, it goes
 * out over the same command path so it lands in the same audit trail, and the
 * card says it is waiting until the log has an outcome. Renaming and deleting
 * touch nothing but the companion's own file, so they stay live regardless of
 * who holds the pen.
 */

const MINUS = '−';

/** Metres -> µm, 2 dp: enough to tell two saved regions apart in 104px. */
function um(metres: number): string {
  return (metres * 1e6).toFixed(2).replace('-', MINUS);
}

/** Radians -> signed degrees, 1 dp. */
function deg(radians: number): string {
  const value = (radians * 180) / Math.PI;
  return `${value < 0 ? MINUS : '+'}${Math.abs(value).toFixed(1)}`;
}

interface CardProps {
  bookmark: Bookmark;
  /** the movement gate is open */
  live: boolean;
  /** short reason the gate is shut, for the tooltip on the disabled card */
  tooltip: string | undefined;
  restoring: boolean;
  onRestore: (bookmark: Bookmark) => void;
  onRename: (bookmark: Bookmark, name: string) => void;
  onDelete: (bookmark: Bookmark) => void;
}

function Card({ bookmark, live, tooltip, restoring, onRestore, onRename, onDelete }: CardProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(bookmark.name);
  const [confirming, setConfirming] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (editing) inputRef.current?.select();
  }, [editing]);

  const commit = () => {
    const name = draft.trim();
    setEditing(false);
    if (!name || name === bookmark.name) return;
    onRename(bookmark, name);
  };

  const restoreLabel = restoring
    ? `Restoring ${bookmark.name}…`
    : `Go to ${bookmark.name} — drives the stage`;

  return (
    <article className="roi-card">
      {/* The thumbnail is the button, and it carries a real `disabled` rather
          than a CSS lock: a greyed-looking control that still fires on Enter is
          how a stage move happens without a pen. */}
      <button
        type="button"
        className="roi-thumb"
        disabled={!live || restoring}
        data-restoring={restoring ? 'true' : 'false'}
        title={live ? restoreLabel : tooltip}
        aria-label={restoreLabel}
        onClick={() => onRestore(bookmark)}
      >
        {bookmark.thumbnail ? (
          <img className="roi-img" src={bookmark.thumbnail} alt="" draggable={false} />
        ) : (
          <span className="roi-nothumb">no frame</span>
        )}
        <span className="roi-prov" data-provenance={bookmark.provenance} aria-hidden="true" />
      </button>

      <div className="roi-nameline">
        {editing ? (
          <input
            ref={inputRef}
            className="roi-input"
            value={draft}
            maxLength={48}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                commit();
              } else if (e.key === 'Escape') {
                e.preventDefault();
                setDraft(bookmark.name);
                setEditing(false);
              }
            }}
          />
        ) : (
          <>
            <button
              type="button"
              className="roi-name"
              title="Rename"
              onClick={() => {
                setDraft(bookmark.name);
                setEditing(true);
              }}
            >
              {bookmark.name}
            </button>
            <button
              type="button"
              className="roi-x"
              title="Delete this region"
              aria-label={`Delete ${bookmark.name}`}
              onClick={() => setConfirming(true)}
            >
              ×
            </button>
          </>
        )}
      </div>

      {confirming ? (
        <div className="roi-confirm" role="group" aria-label="Confirm delete">
          <span className="roi-confirm-q">delete?</span>
          <button
            type="button"
            className="roi-confirm-yes"
            onClick={() => {
              setConfirming(false);
              onDelete(bookmark);
            }}
          >
            yes
          </button>
          <button type="button" className="roi-confirm-no" onClick={() => setConfirming(false)}>
            no
          </button>
        </div>
      ) : (
        <div className="roi-coords">
          <span>{`${um(bookmark.x)} ${um(bookmark.y)} µm`}</span>
          <span>{`z ${um(bookmark.z)} α ${deg(bookmark.alpha)}°`}</span>
        </div>
      )}
    </article>
  );
}

export default function Library() {
  const state = useAppState();
  const { bookmarks, bookmarksSupported, restoring, synced } = state;

  const [open, setOpen] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  // The library is not part of the control burst, so it is read over REST — on
  // mount, and again once the socket has synced, which is also when a companion
  // that has just restarted with the routes would start answering.
  useEffect(() => {
    void fetchBookmarks();
  }, [synced]);

  const gate = gateReason(state);
  const live = gate === null;
  const tooltip = gateTooltip(state);
  const unsupported = bookmarksSupported === false;

  const onSave = async () => {
    setSaving(true);
    setNotice(null);
    const out = await saveBookmark();
    setSaving(false);
    // A 409 is the companion telling us it has nothing worth saving yet ("stage
    // state is stale — acquire/attend first"). Its words, not ours.
    if (!out.ok) setNotice(out.reason ?? 'could not save this region');
  };

  const onRestore = (bookmark: Bookmark) => {
    setNotice(null);
    void restoreBookmark(bookmark.id);
  };

  const onRename = (bookmark: Bookmark, name: string) => {
    void renameBookmark(bookmark.id, name).then((out) => {
      if (!out.ok) setNotice(out.reason ?? 'could not rename this region');
    });
  };

  const onDelete = (bookmark: Bookmark) => {
    void deleteBookmark(bookmark.id).then((out) => {
      if (!out.ok) setNotice(out.reason ?? 'could not delete this region');
    });
  };

  const shown = unsupported ? BOOKMARKS_ABSENT : notice;

  return (
    <section className={open ? 'library library--open' : 'library'}>
      <button
        type="button"
        className="library__head"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <ArchiveIcon size={15} />
        <span className="library__label">Runs &amp; bookmarks</span>
        <span className="library__count mono">{bookmarks.length}</span>
        {open ? <ChevronDownIcon size={14} /> : <ChevronRightIcon size={14} />}
      </button>

      {open && (
        <div className="library__body">
          <button
            type="button"
            className="btn btn--quiet btn--xs btn--block"
            disabled={unsupported || saving}
            title={
              unsupported
                ? BOOKMARKS_ABSENT
                : 'Save the current stage position and the frame on screen'
            }
            onClick={() => void onSave()}
          >
            {saving ? 'Saving…' : 'Save current +'}
          </button>

          {bookmarks.length === 0 ? (
            <p className="library__caption">
              {unsupported ? 'library unavailable' : 'no saved regions yet'}
            </p>
          ) : (
            <div className="roi-row">
              {bookmarks.map((bookmark) => (
                <Card
                  key={bookmark.id}
                  bookmark={bookmark}
                  live={live}
                  tooltip={tooltip}
                  restoring={restoring[bookmark.id] !== undefined}
                  onRestore={onRestore}
                  onRename={onRename}
                  onDelete={onDelete}
                />
              ))}
            </div>
          )}

          {shown && (
            <p className="roi-notice" role="status">
              {shown}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
