import type {
  BundleData,
  JobResponse,
  KnowledgePayload,
  LivePreview,
  LiveSessionState,
} from "../types";

async function request<T>(input: RequestInfo | URL, init?: RequestInit): Promise<T> {
  const response = await fetch(input, init);
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<{ ok: boolean }>("/api/health"),
  knowledge: () => request<KnowledgePayload>("/api/knowledge"),
  createOfflineJob(file: File, language?: string | null) {
    const formData = new FormData();
    formData.append("video", file);
    if (language) {
      formData.append("language", language);
    }
    return request<JobResponse>("/api/offline/jobs", { method: "POST", body: formData });
  },
  getJob(jobId: string) {
    return request<JobResponse>(`/api/jobs/${jobId}`);
  },
  getBundleData(jobId: string) {
    return request<BundleData>(`/api/jobs/${jobId}/bundle-data`);
  },
  getJobVideoUrl(jobId: string) {
    return `/api/jobs/${jobId}/video`;
  },
  startLiveSession() {
    return request<LiveSessionState>("/api/live/sessions", { method: "POST" });
  },
  async pushLiveFrame(sessionId: string, blob: Blob) {
    const formData = new FormData();
    formData.append("frame", blob, "frame.jpg");
    return request<LivePreview>(`/api/live/sessions/${sessionId}/frames`, { method: "POST", body: formData });
  },
  finishLiveSession(sessionId: string, recording: Blob, language?: string | null) {
    const formData = new FormData();
    formData.append("recording", recording, "session.webm");
    if (language) {
      formData.append("language", language);
    }
    return request<JobResponse>(`/api/live/sessions/${sessionId}/finish`, { method: "POST", body: formData });
  },
};
