import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeftIcon } from '../../icons';
import { PeriodicTable } from '../shared/PeriodicTable';
import { MAX_NET_ELEMENTS, fetchMap, fetchNetMap, isDataRootAbsent, outcomeReason } from './client';
import { formatCount, formatKeV, formatLength, shapeLabel } from './format';
import { assignHues, cssRgb, type Rgb } from './hues';
import { NetCache } from './netCache';
import { paintMix, paintSpectrum, paintThumb, paintTotal, type MixLayer, type SpectrumBand } from './paint';
import type { EventRecord, MapPayload, NetElement, NetModel } from './types';

export interface MapViewProps {
  runId: string;
  runLabel: string;
  event: number;
  events: EventRecord[];
  onBack: () => void;
  onOpenEvent: (eventIndex: number) => void;
}

type Mode = 'mix' | 'total';

const QUANT_NOT_YET =
  'Weight and atomic percent need a Cliff–Lorimer quantification that NIMBUS does not have yet: a k-factor set, an absorption correction and a detector solid angle. The columns are drawn here and left empty rather than filled with a number nobody should act on.';

const FALLBACK_RGB: Rgb = [180, 180, 180];

export default function MapView(props: MapViewProps) {
  return <MapBody key={`${props.runId}|${props.event}`} {...props} />;
}

function ElementThumb({ net, rgb, label }: { net: NetElement; rgb: Rgb; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (canvas !== null) paintThumb(canvas, net.net, rgb);
  }, [net, rgb]);
  return <canvas className="rv-el__thumb" ref={ref} role="img" aria-label={label} />;
}

function MapBody({ runId, runLabel, event, events, onBack, onOpenEvent }: MapViewProps) {
  const [map, setMap] = useState<MapPayload | null>(null);
  const [mapError, setMapError] = useState<string | null>(null);
  const [mapAbsent, setMapAbsent] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [nets, setNets] = useState<Map<string, NetElement>>(new Map());
  const [skips, setSkips] = useState<Map<string, string>>(new Map());
  const [model, setModel] = useState<NetModel | null>(null);
  const [netError, setNetError] = useState<string | null>(null);
  const [netBusy, setNetBusy] = useState(false);
  const [capped, setCapped] = useState(false);
  const [mode, setMode] = useState<Mode>('mix');

  const cache = useRef(new NetCache());
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectrumRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    stageRef.current?.focus();
  }, []);

  const publish = useCallback((list: string[]) => {
    const nextNets = new Map<string, NetElement>();
    const nextSkips = new Map<string, string>();
    for (const element of list) {
      const entry = cache.current.peek(element);
      if (entry === undefined) continue;
      if (entry.net !== null) nextNets.set(element, entry.net);
      else if (entry.skip !== null) nextSkips.set(element, entry.skip);
    }
    setNets(nextNets);
    setSkips(nextSkips);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      const out = await fetchMap(runId, event, controller.signal);
      if (out.aborted) return;
      if (!out.ok || out.value === undefined) {
        setMapAbsent(isDataRootAbsent(out));
        setMapError(outcomeReason(out));
        return;
      }
      setMap(out.value);
      setSelected(out.value.elements.slice(0, MAX_NET_ELEMENTS));
    })();
    return () => controller.abort();
  }, [runId, event]);

  useEffect(() => {
    cache.current.retain(selected);
    const missing = selected.filter((el) => !cache.current.has(el));
    if (missing.length === 0) {
      publish(selected);
      return;
    }
    const controller = new AbortController();
    const wanted = missing.slice(0, MAX_NET_ELEMENTS);
    setNetBusy(true);
    void (async () => {
      const out = await fetchNetMap(runId, wanted, event, controller.signal);
      if (out.aborted || controller.signal.aborted) return;
      setNetBusy(false);
      if (!out.ok || out.value === undefined) {
        setNetError(outcomeReason(out));
        return;
      }
      setNetError(null);
      setModel(out.value.model);
      for (const element of out.value.elements) {
        cache.current.write(element.element, { net: element, skip: null });
      }
      for (const skip of out.value.skipped) {
        cache.current.write(skip.element, { net: null, skip: skip.reason });
      }
      for (const element of wanted) {
        if (!cache.current.has(element)) {
          cache.current.write(element, {
            net: null,
            skip: 'the companion returned neither a net map nor a reason for this element',
          });
        }
      }
      cache.current.retain(selected);
      publish(selected);
    })();
    return () => {
      controller.abort();
      setNetBusy(false);
    };
  }, [runId, event, selected, publish]);

  const hues = useMemo(() => assignHues(selected), [selected]);

  const layers = useMemo<MixLayer[]>(() => {
    const out: MixLayer[] = [];
    for (const element of selected) {
      const net = nets.get(element);
      const rgb = hues.get(element);
      if (net === undefined || rgb === undefined) continue;
      out.push({ element, rgb, data: net.net.data, max: net.net.max ?? 1 });
    }
    return out;
  }, [selected, nets, hues]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null || map === null) return;
    if (mode === 'total') paintTotal(canvas, map.total_counts);
    else paintMix(canvas, map.shape, layers, map.total_counts, layers.length === 0 ? 1 : 0.16);
  }, [map, layers, mode]);

  const bands = useMemo<SpectrumBand[]>(() => {
    const out: SpectrumBand[] = [];
    for (const element of selected) {
      const net = nets.get(element);
      const rgb = hues.get(element);
      if (net === undefined || rgb === undefined) continue;
      out.push({ element, rgb, lo: net.window_ev[0], hi: net.window_ev[1] });
    }
    return out;
  }, [selected, nets, hues]);

  const drawSpectrum = useCallback(() => {
    const canvas = spectrumRef.current;
    if (canvas === null || map === null) return;
    paintSpectrum(canvas, map.spectrum.energies, map.spectrum.counts, bands);
  }, [map, bands]);

  useEffect(() => {
    drawSpectrum();
    window.addEventListener('resize', drawSpectrum);
    return () => window.removeEventListener('resize', drawSpectrum);
  }, [drawSpectrum]);

  const toggle = (symbol: string) => {
    setNetError(null);
    if (selected.includes(symbol)) {
      setCapped(false);
      setSelected(selected.filter((e) => e !== symbol));
      return;
    }
    if (selected.length >= MAX_NET_ELEMENTS) {
      setCapped(true);
      return;
    }
    setCapped(false);
    setSelected([...selected, symbol]);
  };

  const mapEvents = events.filter((e) => e.spectrum_image !== undefined);
  const eventName = events.find((e) => e.index === event)?.name ?? `event ${event}`;

  const mixed = layers.map((l) => l.element).join(', ');
  const canvasLabel =
    map === null
      ? `Map of ${eventName} in run ${runId} — not loaded`
      : mode === 'total'
        ? `Total EDS counts for ${eventName} in run ${runId}, ${shapeLabel(map.shape)} pixels, greyscale`
        : layers.length === 0
          ? `Total EDS counts for ${eventName} in run ${runId}, ${shapeLabel(map.shape)} pixels — no element is mixed in`
          : `Net-count colour mix for ${eventName} in run ${runId}, ${shapeLabel(map.shape)} pixels, showing ${mixed}`;

  const announcement =
    mapError !== null
      ? `The map could not be read: ${mapError}`
      : map === null
        ? 'Reading the map'
        : netError !== null
          ? `Net counts could not be read: ${netError}`
          : capped
            ? `${MAX_NET_ELEMENTS} elements is the most one request serves. Drop one before adding another.`
            : netBusy
              ? 'Reading net counts'
              : layers.length === 0
                ? 'No element is mixed in. Showing total counts.'
                : `Showing ${layers.length} element${layers.length === 1 ? '' : 's'}: ${mixed}`;

  return (
    <div className="rv-map">
      <aside className="rv-dock" aria-label="Run contents">
        <button type="button" className="btn btn--quiet btn--sm rv-dock__back" onClick={onBack}>
          <ArrowLeftIcon size={14} />
          {runLabel}
        </button>
        <div className="rv-dock__list">
          {mapEvents.map((e) => (
            <button
              type="button"
              key={e.name}
              className="rv-dock__row"
              data-on={e.index === event}
              aria-pressed={e.index === event}
              onClick={() => onOpenEvent(e.index)}
            >
              <span className="rv-dock__name">{e.name.replace('event_', 'event ')}</span>
              <span className="rv-dock__shape mono">{shapeLabel(e.spectrum_image?.shape)}</span>
            </button>
          ))}
        </div>
      </aside>

      <div
        className="rv-stage"
        ref={stageRef}
        tabIndex={-1}
        role="group"
        aria-label={`Map of ${eventName} in run ${runId}`}
      >
        <p className="rv-sr" role="status" aria-live="polite">
          {announcement}
        </p>
        <div className="rv-stage__bar">
          <div className="seg seg--sm" role="group" aria-label="Map view">
            <button
              type="button"
              className="seg__item"
              aria-pressed={mode === 'mix'}
              onClick={() => setMode('mix')}
            >
              Colour mix
            </button>
            <button
              type="button"
              className="seg__item"
              aria-pressed={mode === 'total'}
              onClick={() => setMode('total')}
            >
              Total counts
            </button>
          </div>
          <span className="rv-stage__meta mono">
            {map === null
              ? '—'
              : `${shapeLabel(map.shape)} · ${map.channels} ch · ${formatLength(map.pixel_size_m)} / px`}
          </span>
        </div>

        <div className="rv-stage__canvas">
          {map === null ? (
            <p className="rv-stage__empty">
              {mapError === null
                ? 'Reading the map…'
                : mapAbsent
                  ? mapError
                  : `This map could not be read: ${mapError}`}
            </p>
          ) : (
            <>
              <canvas className="rv-canvas" ref={canvasRef} role="img" aria-label={canvasLabel} />
              {mode === 'mix' && layers.length > 0 && (
                <div className="rv-legend">
                  {layers.map((layer) => (
                    <span className="rv-legend__chip" key={layer.element}>
                      <span
                        className="rv-legend__dot"
                        style={{ background: cssRgb(layer.rgb) }}
                      />
                      {layer.element}
                    </span>
                  ))}
                </div>
              )}
              {mode === 'mix' && layers.length === 0 && (
                <p className="rv-stage__hint">
                  No element is mixed in yet, so this is the total-counts image. Pick elements on the
                  right to lay net-count maps over it.
                </p>
              )}
            </>
          )}
        </div>

        <div className="rv-spectrum">
          <div className="rv-spectrum__head">
            <span className="rv-section__label">SUMMED SPECTRUM · WHOLE MAP</span>
            <span className="rv-section__note">
              {bands.length === 0
                ? 'shaded bands appear where an element’s peak window sits'
                : `${bands.length} peak window${bands.length === 1 ? '' : 's'} shaded`}
            </span>
          </div>
          <canvas
            className="rv-spectrum__canvas"
            ref={spectrumRef}
            role="img"
            aria-label={
              map === null
                ? 'Summed spectrum — not loaded'
                : `Summed spectrum over the whole map${bands.length === 0 ? '' : `, with peak windows shaded for ${mixed}`}`
            }
          />
        </div>
      </div>

      <aside className="rv-panel" aria-label="Elements">
        <div className="rv-panel__scroll">
          <div className="rv-side__block">
            <div className="rv-section__head">
              <span className="rv-section__label">ELEMENTS</span>
              <span className="rv-section__note">
                {`${selected.length} of ${MAX_NET_ELEMENTS}${netBusy ? ' · reading' : ''}`}
              </span>
            </div>
            {selected.length === 0 && (
              <p className="rv-empty">
                Nothing selected. The run records{' '}
                {map === null || map.elements.length === 0
                  ? 'no expected elements'
                  : map.elements.join(', ')}
                .
              </p>
            )}
            {selected.map((element) => {
              const net = nets.get(element);
              const skip = skips.get(element);
              const rgb = hues.get(element) ?? FALLBACK_RGB;
              return (
                <div className="rv-el" key={element}>
                  {net === undefined ? (
                    <div className="rv-el__thumb rv-el__thumb--none" aria-hidden="true" />
                  ) : (
                    <ElementThumb
                      net={net}
                      rgb={rgb}
                      label={`Net-count map for ${element}, ${shapeLabel(net.net.shape)} pixels`}
                    />
                  )}
                  <span className="rv-el__swatch" style={{ background: cssRgb(rgb) }} aria-hidden="true" />
                  <div className="rv-el__body">
                    <span className="rv-el__sym">{element}</span>
                    <span className="rv-el__line">
                      {net === undefined
                        ? (skip ?? (netBusy ? 'reading…' : 'no net counts'))
                        : `${net.line} ${formatKeV(net.line_ev)} · window ${formatKeV(net.window_ev[0])}–${formatKeV(net.window_ev[1])}`}
                    </span>
                  </div>
                  <div className="rv-el__nums mono">
                    <span className="rv-el__net">
                      {net === undefined ? '—' : `net ${formatCount(net.net_total)}`}
                    </span>
                    <span className="rv-el__quant" title={QUANT_NOT_YET}>
                      wt% —
                    </span>
                    <span className="rv-el__quant" title={QUANT_NOT_YET}>
                      at% —
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn--quiet btn--xs rv-el__drop"
                    onClick={() => toggle(element)}
                    aria-label={`Remove ${element} from the map`}
                  >
                    Drop
                  </button>
                </div>
              );
            })}
            {netError !== null && <p className="rv-note rv-note--warn">{netError}</p>}
            {skips.size > 0 && (
              <ul className="rv-skips">
                {[...skips.entries()].map(([element, reason]) => (
                  <li key={element}>
                    <span className="mono">{element}</span> — {reason}
                  </li>
                ))}
              </ul>
            )}
            {model !== null && (
              <p className="rv-note">
                {`${model.quantity}: ${model.window}; background ${model.background}; ${model.resolution}. ${model.not}.`}
              </p>
            )}
          </div>

          <div className="rv-side__block">
            <div className="rv-section__head">
              <span className="rv-section__label">ADD AN ELEMENT</span>
              <span className="rv-section__note">{`${selected.length} included`}</span>
            </div>
            <PeriodicTable selected={selected} onToggle={toggle} whyId="rv-ptable-why" />
            {capped && (
              <p className="rv-note rv-note--warn">
                {`${MAX_NET_ELEMENTS} elements is all one request serves — each one is a full pass over the cube. Drop one before adding another.`}
              </p>
            )}
          </div>

          <div className="rv-side__block rv-quant">
            <div className="rv-section__head">
              <span className="rv-section__label">QUANTIFICATION</span>
              <span className="rv-section__note">not yet</span>
            </div>
            <div className="rv-quant__row">
              <span className="rv-quant__label">Model</span>
              <span className="rv-quant__field">Cliff–Lorimer</span>
            </div>
            <div className="rv-quant__row">
              <span className="rv-quant__label">Background</span>
              <span className="rv-quant__field">polynomial</span>
            </div>
            <div className="rv-quant__row">
              <span className="rv-quant__label">Absorption</span>
              <span className="rv-quant__field">off</span>
            </div>
            <p className="rv-note rv-note--warn">{QUANT_NOT_YET}</p>
          </div>
        </div>
      </aside>
    </div>
  );
}
