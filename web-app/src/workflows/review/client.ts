import { getJson, type GetOutcome } from '../../api';
import type { MapPayload, NetPayload, RunDetail, RunListing } from './types';

export const MAX_NET_ELEMENTS = 8;

export const DATA_ROOT_UNSET =
  'NIMBUS_DATA_ROOT is not set on the machine running the companion, so there is no place to look for runs. Set it to the directory your runs are archived under and restart the companion.';

export interface ListQuery {
  sampleId?: string | null;
  limit?: number | null;
  refresh?: boolean;
}

function query(parts: Array<[string, string]>): string {
  if (parts.length === 0) return '';
  return `?${parts.map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&')}`;
}

export function listRuns(q: ListQuery, signal?: AbortSignal): Promise<GetOutcome<RunListing>> {
  const parts: Array<[string, string]> = [];
  if (q.sampleId) parts.push(['sample_id', q.sampleId]);
  if (q.limit != null && q.limit > 0) parts.push(['limit', String(q.limit)]);
  if (q.refresh) parts.push(['refresh', 'true']);
  return getJson<RunListing>(`/api/runs${query(parts)}`, signal);
}

export function fetchRunDetail(runId: string, signal?: AbortSignal): Promise<GetOutcome<RunDetail>> {
  return getJson<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`, signal);
}

export function previewUrl(runId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/preview`;
}

function eventPart(event: number | null): Array<[string, string]> {
  return event === null ? [] : [['event', String(event)]];
}

export function fetchMap(
  runId: string,
  event: number | null,
  signal?: AbortSignal,
): Promise<GetOutcome<MapPayload>> {
  return getJson<MapPayload>(
    `/api/runs/${encodeURIComponent(runId)}/map${query(eventPart(event))}`,
    signal,
  );
}

export function fetchNetMap(
  runId: string,
  elements: string[],
  event: number | null,
  signal?: AbortSignal,
): Promise<GetOutcome<NetPayload>> {
  const parts: Array<[string, string]> = [['elements', elements.join(',')], ...eventPart(event)];
  return getJson<NetPayload>(
    `/api/runs/${encodeURIComponent(runId)}/map/net${query(parts)}`,
    signal,
  );
}

export function isDataRootAbsent(out: GetOutcome<unknown>): boolean {
  return out.status === 503;
}

export function outcomeReason(out: GetOutcome<unknown>): string {
  if (out.aborted) return '';
  return out.reason ?? 'the companion refused the read and did not say why';
}
