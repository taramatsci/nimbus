import { useAppState } from '../store';
import {
  GAMMA_MAX,
  GAMMA_MIN,
  autoWindow,
  resetWindow,
  setBlackWhite,
  setColormap,
  setGamma,
  setLocked,
  frameKey,
  useWindowing,
} from '../windowStore';
import type { ColormapName } from '../viewport/colormaps';
import { gradientCss } from '../viewport/colormaps';
import Histogram, { useFrameHistogram } from './Histogram';
import './rail.css';

const COLORMAPS: ColormapName[] = ['grayscale', 'inferno', 'viridis'];

function formatLevel(value: number): string {
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 0.01 || abs >= 1e6)) return value.toExponential(1);
  if (abs >= 100) return value.toFixed(0);
  return value.toFixed(2);
}

export default function WindowPanel() {
  const { frame } = useAppState();
  const win = useWindowing();
  const hist = useFrameHistogram();

  const min = hist ? hist.min : 0;
  const max = hist ? hist.max : 1;
  const span = max > min ? max - min : 1;
  // Give the sliders a little headroom either side of the frame's own range.
  const lo = min - span * 0.05;
  const hi = max + span * 0.05;
  const step = (hi - lo) / 1000;

  const hasFrame = frame != null;

  return (
    <section className="tool" aria-label="Windowing">
      <header className="tool__head">
        <span className="section-label">WINDOWING</span>
        <span className="tool__note">client-side · costs no dose</span>
      </header>

      <div className="tool__body">
        <Histogram hist={hist} win={win} />

        <div className="slider-row">
          <label className="slider-label" htmlFor="win-black">
            Black
          </label>
          <input
            id="win-black"
            className="slider"
            type="range"
            min={lo}
            max={hi}
            step={step}
            value={win.black}
            disabled={!hasFrame}
            onChange={(e) => setBlackWhite(Number(e.target.value), win.white)}
          />
          <span className="slider-value mono">{formatLevel(win.black)}</span>
        </div>

        <div className="slider-row">
          <label className="slider-label" htmlFor="win-white">
            White
          </label>
          <input
            id="win-white"
            className="slider"
            type="range"
            min={lo}
            max={hi}
            step={step}
            value={win.white}
            disabled={!hasFrame}
            onChange={(e) => setBlackWhite(win.black, Number(e.target.value))}
          />
          <span className="slider-value mono">{formatLevel(win.white)}</span>
        </div>

        <div className="slider-row">
          <label className="slider-label" htmlFor="win-gamma">
            Gamma
          </label>
          <input
            id="win-gamma"
            className="slider"
            type="range"
            min={GAMMA_MIN}
            max={GAMMA_MAX}
            step={0.05}
            value={win.gamma}
            onChange={(e) => setGamma(Number(e.target.value))}
          />
          <span className="slider-value mono">{win.gamma.toFixed(2)}</span>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn btn--ghost btn--xs"
            disabled={!frame}
            onClick={() => {
              if (frame) autoWindow(frame.data, frameKey(frame.meta));
            }}
          >
            Auto 0.5–99.5%
          </button>
          <button
            type="button"
            className="btn btn--ghost btn--xs"
            disabled={!hist || !frame}
            onClick={() => {
              // Claim the current frame as windowed, or the unlocked auto-window
              // would immediately overwrite the full range the operator asked for.
              if (hist && frame) resetWindow(hist.min, hist.max, frameKey(frame.meta));
            }}
          >
            Reset
          </button>
          <button
            type="button"
            className="btn btn--ghost btn--xs"
            aria-pressed={win.locked}
            onClick={() => setLocked(!win.locked)}
          >
            Lock
          </button>
        </div>

        <div className="cmap-row">
          {COLORMAPS.map((name) => (
            <button
              key={name}
              type="button"
              className="cmap"
              aria-pressed={win.colormap === name}
              aria-label={name}
              title={name}
              style={{ background: gradientCss(name) }}
              onClick={() => setColormap(name)}
            />
          ))}
        </div>
      </div>
    </section>
  );
}
