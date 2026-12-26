import type { DemoSample, HistorySummary, Investigation, MultimodalCase, RegistryModel, RuntimeTelemetry } from '../types/forensics';

const _rawEnvBase = (import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_API_URL || '').trim();
export const API_BASE = _rawEnvBase.replace(/\/+$/, '');
export const IS_BACKEND_UNCONFIGURED_PROD = !import.meta.env.DEV && !API_BASE;

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs = 20000,
  retries = 0,
): Promise<Response> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(url, { ...init, signal: controller.signal });
      clearTimeout(timer);
      if (attempt < retries && (res.status === 502 || res.status === 503 || res.status === 504)) {
        await new Promise((r) => setTimeout(r, 1200 * (attempt + 1)));
        continue;
      }
      return res;
    } catch (err: any) {
      clearTimeout(timer);
      lastErr = err;
      const isAbort = err?.name === 'AbortError';
      if (attempt < retries && !isAbort) {
        await new Promise((r) => setTimeout(r, 1200 * (attempt + 1)));
        continue;
      }
      if (isAbort) {
        throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s. The backend may be busy or restarting.`);
      }
      if (attempt === retries) {
        const rawMsg = String(err?.message || '');
        if (/failed to fetch|networkerror|load failed/i.test(rawMsg)) {
          throw new Error(
            'Unable to reach the TRUEPIXEL backend (connection dropped or interrupted — the server may have restarted or rejected a large/corrupted file). Please verify file size/format and retry.',
          );
        }
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Network error reaching TRUEPIXEL backend.');
}

export function resolveApiUrl(path: string | null | undefined): string {
  if (!path) return '';
  if (/^https?:\/\//i.test(path) || path.startsWith('blob:') || path.startsWith('data:')) {
    return path;
  }
  if (!API_BASE) return path;
  return `${API_BASE}${path.startsWith('/') ? path : `/${path}`}`;
}

function hydrateInvestigation(inv: Investigation): Investigation {
  return {
    ...inv,
    image_url: resolveApiUrl(inv.image_url),
    thumbnail_url: resolveApiUrl(inv.thumbnail_url),
    ground_truth_mask_url: inv.ground_truth_mask_url ? resolveApiUrl(inv.ground_truth_mask_url) : undefined,
    detectors: (inv.detectors || []).map((d) => ({
      ...d,
      heatmap_url: d.heatmap_url ? resolveApiUrl(d.heatmap_url) : null,
    })),
    forensics: (inv.forensics || []).map((f) => ({
      ...f,
      overlay_url: f.overlay_url ? resolveApiUrl(f.overlay_url) : null,
    })),
    counterfactuals: (inv.counterfactuals || []).map((c) => ({
      ...c,
      overlay_url: c.overlay_url ? resolveApiUrl(c.overlay_url) : null,
    })),
    reports: (inv.reports || []).map((r) => ({
      ...r,
      download_url: resolveApiUrl(r.download_url),
    })),
  };
}

function isJsonResponse(res: Response): boolean {
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  return ct.includes('application/json') || ct.includes('+json');
}

function friendlyNonJsonError(status: number, url: string): string {
  if (IS_BACKEND_UNCONFIGURED_PROD) {
    return (
      'TRUEPIXEL backend API is not connected to this Vercel deployment yet. ' +
      'Deploy the FastAPI Docker backend (Render / Railway / HF Spaces) and set ' +
      'VITE_API_BASE_URL in Vercel Environment Variables, then redeploy.'
    );
  }
  const target = url ? ` (${url})` : '';
  if (status === 502 || status === 503 || status === 504) {
    return (
      `TRUEPIXEL backend service is temporarily unavailable or restarting (HTTP ${status})${target}. ` +
      'Please wait 30–60 seconds for the ML models to finish loading, then click Retry.'
    );
  }
  return (
    `Backend returned a non-JSON response (HTTP ${status})${target}. ` +
    'Verify that VITE_API_BASE_URL points to the running TRUEPIXEL FastAPI service and CORS allows this origin.'
  );
}

async function handleJson<T>(res: Response): Promise<T> {
  const jsonOk = isJsonResponse(res);

  if (!res.ok) {
    let msg = `Request failed (HTTP ${res.status})`;
    if (jsonOk) {
      try {
        const err = await res.json();
        msg = err.detail || err.message || msg;
      } catch {
        // Keep clean HTTP status message rather than exposing raw parser output
      }
    } else {
      msg = friendlyNonJsonError(res.status, res.url);
    }
    throw new Error(msg);
  }

  if (!jsonOk) {
    throw new Error(friendlyNonJsonError(res.status, res.url));
  }

  try {
    return await res.json();
  } catch {
    throw new Error(
      `Backend returned malformed JSON (HTTP ${res.status}). Check backend logs and API routing.`
    );
  }
}

export const api = {
  health: () => fetchWithTimeout(`${API_BASE}/api/health`, {}, 15000, 1).then(handleJson<any>),
  modelsStatus: () => fetchWithTimeout(`${API_BASE}/api/models/status`, {}, 20000, 1).then(handleJson<any>),
  reloadModels: () => fetchWithTimeout(`${API_BASE}/api/models/reload`, { method: 'POST' }, 60000, 0).then(handleJson<any>),
  unloadV2Models: () => fetchWithTimeout(`${API_BASE}/api/models/unload-v2`, { method: 'POST' }, 20000, 0).then(handleJson<any>),
  datasetsStatus: async () => {
    const data = await fetchWithTimeout(`${API_BASE}/api/datasets/status`, {}, 20000, 1).then(handleJson<any>);
    if (Array.isArray(data?.demo_samples)) {
      data.demo_samples = data.demo_samples.map((s: DemoSample) => ({
        ...s,
        image_url: resolveApiUrl(s.image_url),
        gt_mask_url: s.gt_mask_url ? resolveApiUrl(s.gt_mask_url) : undefined,
      }));
    }
    return data;
  },
  inspectDatasets: () => fetchWithTimeout(`${API_BASE}/api/datasets/inspect`, { method: 'POST' }, 120000, 0).then(handleJson<any>),
  samples: async () => {
    const data = await fetchWithTimeout(`${API_BASE}/api/samples`, {}, 20000, 1).then(handleJson<{ samples: DemoSample[] }>);
    return {
      samples: (data.samples || []).map((s) => ({
        ...s,
        image_url: resolveApiUrl(s.image_url),
        gt_mask_url: s.gt_mask_url ? resolveApiUrl(s.gt_mask_url) : undefined,
      })),
    };
  },

  analyzeImage: async (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    const inv = await fetchWithTimeout(`${API_BASE}/api/analyze`, { method: 'POST', body: fd }, 120000, 0).then(handleJson<Investigation>);
    return hydrateInvestigation(inv);
  },

  analyzeSample: async (sampleId: string) => {
    const inv = await fetchWithTimeout(`${API_BASE}/api/analyze/sample`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_id: sampleId }),
    }, 120000, 0).then(handleJson<Investigation>);
    return hydrateInvestigation(inv);
  },

  runCrossExam: async (investigationId: string, detector = 'forgery_detector') => {
    const res = await fetch(`${API_BASE}/api/cross-examination/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ investigation_id: investigationId, detector }),
    }).then(handleJson<{ cross_exam: any; investigation: Investigation }>);
    return { ...res, investigation: hydrateInvestigation(res.investigation) };
  },

  runCounterfactual: async (
    investigationId: string,
    region: { x: number; y: number; w: number; h: number },
    maskMethod = 'compare_all',
    detector = 'forgery_detector',
  ) => {
    const res = await fetch(`${API_BASE}/api/counterfactual/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        investigation_id: investigationId,
        region,
        mask_method: maskMethod,
        detector,
      }),
    }).then(handleJson<{ counterfactual: any; investigation: Investigation }>);
    return {
      counterfactual: {
        ...res.counterfactual,
        overlay_url: res.counterfactual?.overlay_url ? resolveApiUrl(res.counterfactual.overlay_url) : null,
      },
      investigation: hydrateInvestigation(res.investigation),
    };
  },

  sandboxManipulate: async (payload: {
    investigation_id?: string;
    sample_id?: string;
    operation: string;
    region: { x: number; y: number; w: number; h: number };
    target_x: number;
    target_y: number;
    quality: number;
    auto_analyze: boolean;
  }) => {
    const res = await fetch(`${API_BASE}/api/sandbox/manipulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(handleJson<any>);
    return {
      ...res,
      manipulated_url: resolveApiUrl(res.manipulated_url),
      investigation: res.investigation ? hydrateInvestigation(res.investigation) : undefined,
    };
  },

  history: async (sourceType?: string) => {
    const q = sourceType ? `?source_type=${encodeURIComponent(sourceType)}` : '';
    const data = await fetch(`${API_BASE}/api/history${q}`).then(handleJson<{ items: HistorySummary[]; total: number }>);
    return {
      ...data,
      items: (data.items || []).map((h) => ({
        ...h,
        thumbnail_url: resolveApiUrl(h.thumbnail_url),
      })),
    };
  },

  getInvestigation: async (id: string) => {
    const inv = await fetch(`${API_BASE}/api/history/${encodeURIComponent(id)}`).then(handleJson<Investigation>);
    return hydrateInvestigation(inv);
  },

  deleteInvestigation: (id: string) =>
    fetch(`${API_BASE}/api/history/${encodeURIComponent(id)}`, { method: 'DELETE' }).then(handleJson<any>),

  exportReport: async (id: string, format: 'pdf' | 'json' = 'pdf') => {
    const res = await fetch(`${API_BASE}/api/report/${encodeURIComponent(id)}/export?format=${format}`, {
      method: 'POST',
    }).then(handleJson<{ investigation_id: string; format: string; download_url: string }>);
    return { ...res, download_url: resolveApiUrl(res.download_url) };
  },

  // --- TRUEPIXEL V2 Multimodal & Model Registry Endpoints ---
  modelsRegistry: () =>
    fetchWithTimeout(`${API_BASE}/api/models/registry`, {}, 20000, 1).then(
      handleJson<{ summary: Record<string, number>; runtime_telemetry?: RuntimeTelemetry; models: RegistryModel[] }>
    ),

  analyzeGeneratorAttribution: async (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    const data = await fetchWithTimeout(`${API_BASE}/api/analyze/generator-attribution`, { method: 'POST', body: fd }, 120000, 0).then(handleJson<MultimodalCase>);
    return hydrateMultimodal(data);
  },

  analyzeVideo: async (file: File, maxFrames = 12) => {
    const fd = new FormData();
    fd.append('file', file);
    const data = await fetchWithTimeout(`${API_BASE}/api/analyze/video?max_frames=${maxFrames}`, { method: 'POST', body: fd }, 180000, 0).then(handleJson<MultimodalCase>);
    return hydrateMultimodal(data);
  },

  analyzeAudio: async (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    const data = await fetchWithTimeout(`${API_BASE}/api/analyze/audio`, { method: 'POST', body: fd }, 180000, 0).then(handleJson<MultimodalCase>);
    return hydrateMultimodal(data);
  },

  multimodalHistory: async (modality?: string) => {
    const q = modality ? `?modality=${encodeURIComponent(modality)}` : '';
    const data = await fetchWithTimeout(`${API_BASE}/api/multimodal/history${q}`, {}, 20000, 1).then(handleJson<{ items: MultimodalCase[]; total: number }>);
    return { ...data, items: (data.items || []).map(hydrateMultimodal) };
  },

  deleteMultimodal: (id: string) =>
    fetchWithTimeout(`${API_BASE}/api/multimodal/${encodeURIComponent(id)}`, { method: 'DELETE' }, 15000, 0).then(handleJson<any>),

  exportMultimodalReport: async (id: string, format: 'pdf' | 'json' = 'pdf') => {
    const res = await fetchWithTimeout(`${API_BASE}/api/multimodal/${encodeURIComponent(id)}/export?format=${format}`, {
      method: 'POST',
    }, 60000, 0).then(handleJson<{ investigation_id: string; format: string; download_url: string }>);
    return { ...res, download_url: resolveApiUrl(res.download_url) };
  },
};

function hydrateMultimodal(c: MultimodalCase): MultimodalCase {
  const res = { ...(c.result || {}) };
  if (Array.isArray(res.frames)) {
    res.frames = res.frames.map((f: any) => ({
      ...f,
      thumbnail_url: f.thumbnail_url ? resolveApiUrl(f.thumbnail_url) : null,
    }));
  }
  if (res.waveform_url) res.waveform_url = resolveApiUrl(res.waveform_url);
  if (res.spectrogram_url) res.spectrogram_url = resolveApiUrl(res.spectrogram_url);
  return {
    ...c,
    media_url: c.media_url ? resolveApiUrl(c.media_url) : null,
    report_download_url: resolveApiUrl(c.report_download_url),
    json_download_url: resolveApiUrl(c.json_download_url),
    result: res,
  };
}
