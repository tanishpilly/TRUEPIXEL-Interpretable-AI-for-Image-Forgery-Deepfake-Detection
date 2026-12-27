import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { api } from '../services/api';
import type { MultimodalCase } from '../types/forensics';

export const MAX_VIDEO_BYTES = 150 * 1024 * 1024; // 150 MiB (matches backend streaming limit)

export interface VideoForensicsContextValue {
  file: File | null;
  previewUrl: string | null;
  maxFrames: number;
  busy: boolean;
  error: string | null;
  result: MultimodalCase | null;
  setMaxFrames: (n: number) => void;
  setError: (msg: string | null) => void;
  stageFile: (f: File) => void;
  clearVideo: () => void;
  runVideo: (effectiveMaxFrames?: number) => Promise<void>;
}

const VideoForensicsContext = createContext<VideoForensicsContextValue | null>(null);

/**
 * Pure in-memory session store for Video Forensics.
 *
 * - Survives sidebar navigation across all pages without unmounting.
 * - NEVER stores raw File bytes or base64 data in localStorage/sessionStorage.
 * - Manages object URL lifecycle safely:
 *     * Never revokes when VideoForensicsPage unmounts.
 *     * Revokes previous URL when replaced by a different video.
 *     * Revokes on explicit Clear.
 *     * Revokes on provider disposal (app unmount).
 * - Executes `runVideo` at provider level so navigating mid-analysis cannot
 *   trigger duplicate uploads or drop the finished result.
 */
export function VideoForensicsProvider({ children }: { children: React.ReactNode }) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [maxFrames, setMaxFrames] = useState<number>(10);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MultimodalCase | null>(null);

  const previewUrlRef = useRef<string | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const requestIdRef = useRef<number>(0);

  const revokeCurrentUrl = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      revokeCurrentUrl();
    };
  }, [revokeCurrentUrl]);

  const stageFile = useCallback(
    (f: File) => {
      if (inFlightRef.current) {
        setError('Wait for the current video analysis to finish before switching files.');
        return;
      }
      if (f.size > MAX_VIDEO_BYTES) {
        setError(`Video is ${(f.size / (1024 * 1024)).toFixed(1)} MB — maximum allowed size is 150 MB.`);
        return;
      }
      // Replace existing object URL safely without leaking the previous blob handle
      revokeCurrentUrl();
      const nextUrl = URL.createObjectURL(f);
      previewUrlRef.current = nextUrl;
      requestIdRef.current += 1;
      setFile(f);
      setPreviewUrl(nextUrl);
      setResult(null);
      setError(null);
    },
    [revokeCurrentUrl],
  );

  const clearVideo = useCallback(() => {
    if (inFlightRef.current) return;
    revokeCurrentUrl();
    requestIdRef.current += 1;
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  }, [revokeCurrentUrl]);

  const runVideo = useCallback(
    async (effectiveMaxFrames?: number) => {
      if (!file || inFlightRef.current) return;
      inFlightRef.current = true;
      const reqId = ++requestIdRef.current;
      const framesToUse = effectiveMaxFrames ?? maxFrames;
      setBusy(true);
      setError(null);
      try {
        const data = await api.analyzeVideo(file, framesToUse);
        if (requestIdRef.current === reqId) {
          setResult(data);
        }
      } catch (e: any) {
        if (requestIdRef.current === reqId) {
          setError(e?.message || 'Video analysis failed.');
        }
      } finally {
        inFlightRef.current = false;
        setBusy(false);
      }
    },
    [file, maxFrames],
  );

  return (
    <VideoForensicsContext.Provider
      value={{
        file,
        previewUrl,
        maxFrames,
        busy,
        error,
        result,
        setMaxFrames,
        setError,
        stageFile,
        clearVideo,
        runVideo,
      }}
    >
      {children}
    </VideoForensicsContext.Provider>
  );
}

export function useVideoForensics(): VideoForensicsContextValue {
  const ctx = useContext(VideoForensicsContext);
  if (!ctx) {
    throw new Error('useVideoForensics must be used within VideoForensicsProvider');
  }
  return ctx;
}
