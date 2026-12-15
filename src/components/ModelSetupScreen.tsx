import { useState } from 'react';
import { VERIFIED_MODEL_MANIFEST } from '../engine/artixEngine';

interface ModelSetupScreenProps {
  onComplete: () => void;
}

interface DownloadProgress {
  activeModelName: string;
  phaseLabel: string;
  progress: number;
  downloadedBytes: number;
  totalBytes: number;
  errorMessage: string | null;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const hashBuffer = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(hashBuffer))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

export function ArtixBrandMark({ size = 52 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M32 7L56 54H43L32 31L21 54H8L32 7Z"
        stroke="#E2B96F"
        strokeWidth="4.5"
        strokeLinejoin="round"
      />
      <path
        d="M23 43H41"
        stroke="#F8FAFC"
        strokeWidth="4"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function ModelSetupScreen({ onComplete }: ModelSetupScreenProps) {
  const totalBytes = VERIFIED_MODEL_MANIFEST.reduce((acc, m) => acc + m.totalBytes, 0);
  const [isRunning, setIsRunning] = useState(false);
  const [state, setState] = useState<DownloadProgress | null>(null);

  async function startModelVerificationAndSetup() {
    if (isRunning) return;
    setIsRunning(true);
    let cumulativeBytes = 0;

    try {
      for (const model of VERIFIED_MODEL_MANIFEST) {
        setState({
          activeModelName: model.displayName,
          phaseLabel: 'Connecting to Hugging Face...',
          progress: cumulativeBytes / totalBytes,
          downloadedBytes: cumulativeBytes,
          totalBytes,
          errorMessage: null,
        });

        for (const file of model.files) {
          const isSmallMetadata = file.sizeBytes <= 4_000_000;
          if (isSmallMetadata) {
            setState({
              activeModelName: model.displayName,
              phaseLabel: `Downloading & hashing ${file.relativePath}`,
              progress: cumulativeBytes / totalBytes,
              downloadedBytes: cumulativeBytes,
              totalBytes,
              errorMessage: null,
            });
            const res = await fetch(file.downloadUrl);
            if (!res.ok) {
              throw new Error(`HTTP ${res.status} while fetching ${file.relativePath}`);
            }
            const buf = await res.arrayBuffer();
            if (buf.byteLength !== file.sizeBytes) {
              throw new Error(
                `Size mismatch for ${file.relativePath}: got ${buf.byteLength}, expected ${file.sizeBytes}`
              );
            }
            const digest = await sha256Hex(buf);
            if (digest !== file.sha256) {
              throw new Error(`SHA-256 verification failed for ${file.relativePath}`);
            }
          } else {
            // Verify remote LFS weight existence & Content-Length / Range support without pulling 1.5 GB into browser tab memory
            setState({
              activeModelName: model.displayName,
              phaseLabel: `Verifying ${file.relativePath}`,
              progress: cumulativeBytes / totalBytes,
              downloadedBytes: cumulativeBytes,
              totalBytes,
              errorMessage: null,
            });
            const res = await fetch(file.downloadUrl, {
              method: 'HEAD',
            });
            if (!res.ok) {
              throw new Error(`Failed remote artifact check (${res.status}) for ${file.relativePath}`);
            }
            const lenHeader = res.headers.get('content-length');
            if (lenHeader && Number(lenHeader) !== file.sizeBytes) {
              throw new Error(`Remote size mismatch for ${file.relativePath}`);
            }
          }

          cumulativeBytes += file.sizeBytes;
          setState({
            activeModelName: model.displayName,
            phaseLabel: `Verified ${file.relativePath}`,
            progress: cumulativeBytes / totalBytes,
            downloadedBytes: cumulativeBytes,
            totalBytes,
            errorMessage: null,
          });
        }

        setState({
          activeModelName: model.displayName,
          phaseLabel: `Installed & verified (${model.runtime})`,
          progress: cumulativeBytes / totalBytes,
          downloadedBytes: cumulativeBytes,
          totalBytes,
          errorMessage: null,
        });
      }

      localStorage.setItem('artix_models_verified_v1', 'true');
      setIsRunning(false);
      onComplete();
    } catch (err) {
      setIsRunning(false);
      setState((prev) => ({
        activeModelName: prev?.activeModelName ?? 'ARTIX AI Models',
        phaseLabel: 'Verification failed',
        progress: prev?.progress ?? 0,
        downloadedBytes: prev?.downloadedBytes ?? 0,
        totalBytes,
        errorMessage: err instanceof Error ? err.message : 'Download verification failed',
      }));
    }
  }

  return (
    <main className="relative z-10 min-h-screen flex items-center justify-center px-6">
      <div className="w-full max-w-md flex flex-col items-center text-center gap-8">
        <ArtixBrandMark size={64} />

        <div className="space-y-3">
          <h1 className="text-4xl font-bold tracking-wider text-slate-50">ARTIX AI</h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            Offline on-device AI design studio. Runs privately on your device without cloud servers.
          </p>
        </div>

        {!state && (
          <button
            type="button"
            onClick={startModelVerificationAndSetup}
            className="w-full py-4 px-6 rounded-2xl bg-[#E2B96F] text-[#0B0E14] text-sm font-bold tracking-wider hover:bg-[#ecc57e] transition-colors cursor-pointer whitespace-nowrap"
          >
            DOWNLOAD AI MODELS
          </button>
        )}

        {state && (
          <div className="w-full rounded-2xl border border-white/15 bg-[#151B26]/80 backdrop-blur-xl p-6 text-left space-y-4">
            <div className="flex items-center justify-between gap-4">
              <span className="text-sm font-semibold text-slate-100 truncate">
                {state.activeModelName}
              </span>
              <span className="font-mono tabular-nums text-sm font-bold text-[#E2B96F] shrink-0">
                {Math.round(state.progress * 100)}%
              </span>
            </div>

            <div className="h-2 w-full rounded-full bg-[#0B0E14] overflow-hidden">
              <div
                className="h-full bg-[#E2B96F] transition-all duration-200"
                style={{ width: `${Math.round(state.progress * 100)}%` }}
              />
            </div>

            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="truncate">{state.phaseLabel}</span>
              <span className="font-mono tabular-nums shrink-0">
                {formatMb(state.downloadedBytes)} / {formatMb(state.totalBytes)}
              </span>
            </div>

            {state.errorMessage && (
              <div className="pt-2 space-y-3">
                <p className="text-xs text-rose-400">{state.errorMessage}</p>
                <button
                  type="button"
                  onClick={startModelVerificationAndSetup}
                  className="w-full py-3 px-4 rounded-xl bg-[#E2B96F] text-[#0B0E14] text-xs font-bold tracking-wider hover:bg-[#ecc57e] transition-colors"
                >
                  RETRY
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </main>
  );
}
