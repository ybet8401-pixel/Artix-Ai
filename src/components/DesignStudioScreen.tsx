import { useEffect, useRef, useState } from 'react';
import { ImagePlus, Send, X } from 'lucide-react';
import {
  applyActionCommand,
  createNewDesignDocument,
  planActionFromCommand,
  type ActionCommand,
  type DesignDocument,
  type DesignLayer,
  type ReferenceDesignAnalysis,
} from '../engine/artixEngine';
import { ArtixBrandMark } from './ModelSetupScreen';

const STORAGE_KEY = 'artix_studio_last_project_v2';

interface UploadedReference {
  id: string;
  name: string;
  dataUrl: string;
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (n: number) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0');
  return `#${clamp(r)}${clamp(g)}${clamp(b)}`.toUpperCase();
}

function analyzeImageElement(img: HTMLImageElement): ReferenceDesignAnalysis {
  const offscreen = document.createElement('canvas');
  offscreen.width = 64;
  offscreen.height = 64;
  const ctx = offscreen.getContext('2d')!;
  ctx.drawImage(img, 0, 0, 64, 64);
  const data = ctx.getImageData(0, 0, 64, 64).data;

  const quads = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
  let lumaSum = 0;
  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 64; x++) {
      const idx = (y * 64 + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      lumaSum += (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
      const q = (y >= 32 ? 2 : 0) + (x >= 32 ? 1 : 0);
      quads[q][0] += r;
      quads[q][1] += g;
      quads[q][2] += b;
      quads[q][3] += 1;
    }
  }
  const hexes = quads.map((q) => rgbToHex(q[0] / q[3], q[1] / q[3], q[2] / q[3]));
  const meanLuma = lumaSum / (64 * 64);

  return {
    aspectRatio: `${img.width}:${img.height}`,
    palette: {
      dominantBackground: hexes[0],
      secondarySurface: hexes[1],
      accentPrimary: hexes[2],
      accentSecondary: hexes[3],
    },
    composition: {
      layoutStyle: 'multi-element-structured',
      lightingMood: meanLuma < 0.45 ? 'low-key-dramatic' : 'high-key-editorial',
      contrastLevel: 'balanced',
      shadowDepth: 0.48,
    },
    detectedRegions: [
      { role: 'headline_zone', xRatio: 0.08, yRatio: 0.12, widthRatio: 0.84, heightRatio: 0.18 },
      { role: 'focal_subject', xRatio: 0.14, yRatio: 0.34, widthRatio: 0.72, heightRatio: 0.42 },
      { role: 'brand_footer', xRatio: 0.08, yRatio: 0.78, widthRatio: 0.14, heightRatio: 0.14 },
    ],
    styleProfile: {
      paletteHex: hexes,
      typographyMood: meanLuma < 0.45 ? 'bold-editorial-display' : 'clean-modern-sans',
      lightingPromptHint: `${meanLuma < 0.45 ? 'low-key' : 'bright'} studio composition`,
      backgroundHex: hexes[0],
      recommendedTextHex: meanLuma < 0.55 ? '#F8FAFC' : '#0F172A',
    },
  };
}

function generateProceduralVisualBackdrop(
  prompt: string,
  width: number,
  height: number,
  analysis: ReferenceDesignAnalysis | null
): string {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d')!;

  let seed = 0;
  for (let i = 0; i < prompt.length; i++) {
    seed = (seed * 31 + prompt.charCodeAt(i)) >>> 0;
  }
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  const baseBg = analysis?.styleProfile.backgroundHex ?? '#0F172A';
  const accent = analysis?.styleProfile.paletteHex?.[2] ?? '#E2B96F';
  const secondary = analysis?.styleProfile.paletteHex?.[1] ?? '#1E3A5F';

  ctx.fillStyle = baseBg;
  ctx.fillRect(0, 0, width, height);

  // Depth lighting sweeps guided by prompt hash + reference palette
  for (let i = 0; i < 3; i++) {
    const gx = width * (0.2 + rand() * 0.6);
    const gy = height * (0.2 + rand() * 0.6);
    const rad = Math.max(width, height) * (0.35 + rand() * 0.35);
    const grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, rad);
    grad.addColorStop(0, i === 0 ? `${accent}55` : `${secondary}66`);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
  }

  // Geometric architectural planes
  ctx.strokeStyle = `${accent}33`;
  ctx.lineWidth = 2;
  for (let i = 0; i < 4; i++) {
    const rx = width * (0.1 + rand() * 0.45);
    const ry = height * (0.1 + rand() * 0.45);
    const rw = width * (0.25 + rand() * 0.35);
    const rh = height * (0.15 + rand() * 0.3);
    ctx.beginPath();
    ctx.roundRect(rx, ry, rw, rh, 28);
    ctx.stroke();
  }

  return c.toDataURL('image/png');
}

interface DesignStudioScreenProps {
  onComputeActiveChange?: (active: boolean) => void;
}

export function DesignStudioScreen({ onComputeActiveChange }: DesignStudioScreenProps) {
  const [references, setReferences] = useState<UploadedReference[]>([]);
  const [description, setDescription] = useState('');
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isCreating, setIsCreating] = useState(false);
  const [stageText, setStageText] = useState('');

  const [documentState, setDocumentState] = useState<DesignDocument | null>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? (JSON.parse(saved) as DesignDocument) : null;
    } catch {
      return null;
    }
  });
  const [selectedLayerId, setSelectedLayerId] = useState<string>('layer_headline');
  const [isEditing, setIsEditing] = useState(false);
  const [editCommand, setEditCommand] = useState('');
  const [lastAction, setLastAction] = useState<ActionCommand | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bgImgCacheRef = useRef<Record<string, HTMLImageElement>>({});
  const dragRef = useRef<{ startX: number; startY: number } | null>(null);

  useEffect(() => {
    try {
      if (documentState) {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(documentState));
      } else {
        localStorage.removeItem(STORAGE_KEY);
      }
    } catch {
      // Ignore storage quota
    }
  }, [documentState]);

  function renderDocument(canvas: HTMLCanvasElement, doc: DesignDocument, excludeBg: boolean) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = doc.canvasWidth;
    canvas.height = doc.canvasHeight;
    ctx.clearRect(0, 0, doc.canvasWidth, doc.canvasHeight);

    if (!excludeBg) {
      ctx.fillStyle = '#0F172A';
      ctx.fillRect(0, 0, doc.canvasWidth, doc.canvasHeight);
    }

    const ordered = [...doc.layers]
      .filter((l) => l.visible)
      .filter((l) => !(excludeBg && l.type === 'BACKGROUND'))
      .sort((a, b) => a.zIndex - b.zIndex);

    for (const layer of ordered) {
      ctx.save();
      ctx.globalAlpha = layer.opacity;
      const cx = layer.x + layer.width / 2;
      const cy = layer.y + layer.height / 2;

      if (layer.type === 'BACKGROUND' && layer.assetDataUrl) {
        const cached = bgImgCacheRef.current[layer.assetDataUrl];
        if (cached && cached.complete) {
          ctx.drawImage(cached, layer.x, layer.y, layer.width, layer.height);
        } else {
          ctx.fillStyle = layer.fillColorHex ?? '#0F172A';
          ctx.fillRect(layer.x, layer.y, layer.width, layer.height);
        }
      } else if (layer.type === 'GRADIENT') {
        const grad = ctx.createLinearGradient(layer.x, layer.y, layer.x, layer.y + layer.height);
        grad.addColorStop(0, 'rgba(11, 14, 20, 0.08)');
        grad.addColorStop(1, layer.gradientEndHex ?? '#0B0E14');
        ctx.fillStyle = grad;
        ctx.fillRect(layer.x, layer.y, layer.width, layer.height);
      } else if (layer.type === 'TEXT') {
        const fontPx = Math.round((layer.fontSizeSp ?? 50) * 1.35);
        ctx.font = `700 ${fontPx}px "Plus Jakarta Sans", Tahoma, sans-serif`;
        ctx.fillStyle = layer.textColorHex ?? '#F8FAFC';
        ctx.direction = layer.isRtl ? 'rtl' : 'ltr';
        ctx.textAlign = layer.isRtl ? 'right' : 'left';
        ctx.textBaseline = 'top';
        const anchorX = layer.isRtl ? layer.x + layer.width : layer.x;
        ctx.fillText(layer.textContent ?? '', anchorX, layer.y, layer.width);
      } else if (layer.type === 'LOGO') {
        ctx.fillStyle = layer.fillColorHex ?? '#E2B96F';
        ctx.beginPath();
        ctx.roundRect(layer.x, layer.y, layer.width, layer.height, layer.cornerRadius);
        ctx.fill();

        ctx.fillStyle = layer.textColorHex ?? '#0B0E14';
        ctx.font = `700 ${Math.round(layer.height * 0.25)}px "Plus Jakarta Sans", sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(layer.textContent ?? 'ARTIX', cx, cy);
      } else {
        ctx.fillStyle = layer.fillColorHex ?? '#1E293B';
        ctx.beginPath();
        ctx.roundRect(layer.x, layer.y, layer.width, layer.height, layer.cornerRadius);
        ctx.fill();
      }
      ctx.restore();
    }
  }

  useEffect(() => {
    if (!documentState || !canvasRef.current) return;
    const bgUrl = documentState.layers.find((l) => l.type === 'BACKGROUND')?.assetDataUrl;
    if (bgUrl && !bgImgCacheRef.current[bgUrl]) {
      const img = new Image();
      img.onload = () => {
        if (canvasRef.current && documentState) {
          renderDocument(canvasRef.current, documentState, false);
        }
      };
      img.src = bgUrl;
      bgImgCacheRef.current[bgUrl] = img;
    }
    renderDocument(canvasRef.current, documentState, false);
  }, [documentState]);

  function handlePickReferences(files: FileList | null) {
    if (!files || files.length === 0) return;
    Array.from(files).slice(0, 4).forEach((file) => {
      const reader = new FileReader();
      reader.onload = () => {
        const result = typeof reader.result === 'string' ? reader.result : '';
        if (result) {
          setReferences((prev) => [
            ...prev.slice(0, 3),
            { id: `${Date.now()}_${file.name}`, name: file.name, dataUrl: result },
          ]);
        }
      };
      reader.readAsDataURL(file);
    });
  }

  async function handleCreateDesign() {
    const cleanPrompt = description.trim();
    if (!cleanPrompt) {
      setValidationError('Please describe the design you want to create.');
      return;
    }

    setValidationError(null);
    setSaveMessage(null);
    setIsCreating(true);
    onComputeActiveChange?.(true);

    try {
      let analysis: ReferenceDesignAnalysis | null = null;
      if (references.length > 0) {
        setStageText('Analyzing reference design...');
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('Failed to read reference image'));
          el.src = references[0].dataUrl;
        });
        analysis = analyzeImageElement(img);
      }

      setStageText('Generating layered composition...');
      const bgDataUrl = generateProceduralVisualBackdrop(cleanPrompt, 1080, 1080, analysis);
      const doc = createNewDesignDocument({
        title: cleanPrompt.slice(0, 42),
        prompt: cleanPrompt,
        headlineText: cleanPrompt.slice(0, 64),
        preset: 'INSTAGRAM_POST',
        languageCode: /[\u0600-\u06FF]/.test(cleanPrompt) ? 'ar' : 'en',
        referenceAnalysis: analysis,
      });

      const docWithBg: DesignDocument = {
        ...doc,
        layers: doc.layers.map((l) =>
          l.type === 'BACKGROUND' ? { ...l, assetDataUrl: bgDataUrl } : l
        ),
      };

      setDocumentState(docWithBg);
      setSelectedLayerId('layer_headline');
      setLastAction(null);
      setIsEditing(false);
    } finally {
      setIsCreating(false);
      setStageText('');
      onComputeActiveChange?.(false);
    }
  }

  function handleSaveFile(format: 'png' | 'jpeg') {
    if (!documentState) return;
    const offscreen = document.createElement('canvas');
    renderDocument(offscreen, documentState, false);
    offscreen.toBlob(
      (blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${documentState.id}.${format === 'png' ? 'png' : 'jpg'}`;
        a.click();
        URL.revokeObjectURL(url);
        setSaveMessage(`Saved ${format.toUpperCase()} (${blob.size.toLocaleString()} bytes)`);
      },
      `image/${format}`,
      0.95
    );
  }

  function updateSelectedLayer(updater: (layer: DesignLayer) => DesignLayer) {
    if (!documentState) return;
    setDocumentState({
      ...documentState,
      layers: documentState.layers.map((l) => (l.id === selectedLayerId ? updater(l) : l)),
      updatedAtEpochMs: Date.now(),
    });
  }

  function handleApplyEditCommand() {
    if (!documentState || !editCommand.trim()) return;
    const action = planActionFromCommand(editCommand, documentState, selectedLayerId);
    setLastAction(action);
    setDocumentState(applyActionCommand(documentState, action));
    setEditCommand('');
  }

  // RESULT & MULTI-LAYER EDIT VIEW
  if (documentState) {
    const selectedLayer = documentState.layers.find((l) => l.id === selectedLayerId) ?? null;
    return (
      <main className="relative z-10 min-h-screen flex items-center justify-center px-5 py-8">
        <div className="w-full max-w-xl space-y-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <ArtixBrandMark size={26} />
              <span className="text-base font-bold tracking-wider text-slate-100">ARTIX AI</span>
            </div>
            <button
              type="button"
              onClick={() => {
                setDocumentState(null);
                setIsEditing(false);
                setSaveMessage(null);
                setLastAction(null);
              }}
              className="text-xs font-semibold text-[#E2B96F] hover:text-[#ecc57e] cursor-pointer whitespace-nowrap"
            >
              New Design
            </button>
          </div>

          <div className="rounded-2xl border border-white/15 bg-[#151B26]/80 backdrop-blur-xl p-4 flex justify-center">
            <canvas
              ref={canvasRef}
              data-testid="artix-result-canvas"
              onMouseDown={(e) => {
                if (isEditing) dragRef.current = { startX: e.clientX, startY: e.clientY };
              }}
              onMouseMove={(e) => {
                if (!isEditing || !dragRef.current || !canvasRef.current) return;
                const rect = canvasRef.current.getBoundingClientRect();
                const scale = documentState.canvasWidth / Math.max(1, rect.width);
                const dx = (e.clientX - dragRef.current.startX) * scale;
                const dy = (e.clientY - dragRef.current.startY) * scale;
                dragRef.current = { startX: e.clientX, startY: e.clientY };
                updateSelectedLayer((l) => ({ ...l, x: Math.round(l.x + dx), y: Math.round(l.y + dy) }));
              }}
              onMouseUp={() => {
                dragRef.current = null;
              }}
              onMouseLeave={() => {
                dragRef.current = null;
              }}
              className={`w-full max-h-[460px] object-contain rounded-xl border border-white/10 ${
                isEditing ? 'cursor-move' : ''
              }`}
            />
          </div>

          <div className="grid grid-cols-3 gap-3">
            <button
              type="button"
              onClick={() => setIsEditing((v) => !v)}
              className="py-3 px-4 rounded-xl border border-white/15 bg-[#151B26]/80 text-xs font-semibold text-slate-100 hover:border-[#E2B96F] transition-colors cursor-pointer"
            >
              {isEditing ? 'Done' : 'Edit'}
            </button>
            <button
              type="button"
              onClick={() => handleSaveFile('png')}
              className="py-3 px-4 rounded-xl bg-[#E2B96F] text-[#0B0E14] text-xs font-bold hover:bg-[#ecc57e] transition-colors cursor-pointer"
            >
              Save PNG
            </button>
            <button
              type="button"
              onClick={() => handleSaveFile('jpeg')}
              className="py-3 px-4 rounded-xl border border-white/15 bg-[#151B26]/80 text-xs font-semibold text-slate-100 hover:border-[#E2B96F] transition-colors cursor-pointer"
            >
              Save JPG
            </button>
          </div>

          {saveMessage && <div className="text-xs font-mono text-emerald-400 text-center">{saveMessage}</div>}

          {isEditing && (
            <div className="rounded-2xl border border-white/15 bg-[#151B26]/85 backdrop-blur-xl p-4 space-y-4">
              <div className="flex flex-wrap gap-2">
                {documentState.layers.map((layer) => (
                  <button
                    key={layer.id}
                    type="button"
                    onClick={() => setSelectedLayerId(layer.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs transition-colors cursor-pointer ${
                      layer.id === selectedLayerId
                        ? 'bg-[#E2B96F] text-[#0B0E14] font-semibold'
                        : 'bg-[#0B0E14]/80 text-slate-300 border border-white/10'
                    }`}
                  >
                    {layer.name}
                  </button>
                ))}
              </div>

              {selectedLayer && (
                <div className="space-y-3">
                  {selectedLayer.textContent !== undefined && (
                    <input
                      type="text"
                      dir="auto"
                      value={selectedLayer.textContent}
                      onChange={(e) => updateSelectedLayer((l) => ({ ...l, textContent: e.target.value }))}
                      aria-label="Edit Layer Text"
                      className="w-full rounded-xl border border-white/15 bg-[#0B0E14]/90 px-3 py-2 text-sm text-slate-100"
                    />
                  )}
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-xs text-slate-400">Opacity</span>
                    <input
                      type="range"
                      min={0.1}
                      max={1}
                      step={0.05}
                      value={selectedLayer.opacity}
                      onChange={(e) => updateSelectedLayer((l) => ({ ...l, opacity: Number(e.target.value) }))}
                      className="flex-1 accent-[#E2B96F]"
                    />
                  </div>
                </div>
              )}

              {lastAction && (
                <pre className="rounded-xl bg-[#0B0E14]/90 p-2.5 text-[11px] font-mono text-emerald-400 overflow-x-auto">
                  {JSON.stringify(lastAction)}
                </pre>
              )}

              <div className="flex gap-2">
                <input
                  type="text"
                  dir="auto"
                  value={editCommand}
                  onChange={(e) => setEditCommand(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleApplyEditCommand()}
                  placeholder="كبّر الشعار، غيّر العنوان، اجعل الخلفية زرقاء..."
                  className="flex-1 rounded-xl border border-white/15 bg-[#0B0E14]/90 px-3 py-2.5 text-sm text-slate-100"
                />
                <button
                  type="button"
                  aria-label="Apply AI Edit"
                  onClick={handleApplyEditCommand}
                  className="px-4 rounded-xl bg-[#E2B96F] text-[#0B0E14] flex items-center justify-center hover:bg-[#ecc57e] cursor-pointer"
                >
                  <Send className="w-4 h-4" />
                </button>
              </div>
            </div>
          )}
        </div>
      </main>
    );
  }

  // SCREEN 2: EXACT 4-ELEMENT DESIGN CREATION SCREEN
  return (
    <main className="relative z-10 min-h-screen flex items-center justify-center px-6 py-10">
      <div className="w-full max-w-xl flex flex-col gap-6">
        {/* Element 1: ARTIX AI + small professional logo */}
        <div className="flex items-center justify-center gap-3">
          <ArtixBrandMark size={30} />
          <span className="text-xl font-bold tracking-wider text-slate-50">ARTIX AI</span>
        </div>

        {/* Element 2: Large central area to add Reference Design(s) */}
        <div className="rounded-2xl border border-white/15 bg-[#151B26]/75 backdrop-blur-xl p-5">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => handlePickReferences(e.target.files)}
          />

          {references.length === 0 ? (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full h-44 rounded-xl border border-dashed border-white/20 hover:border-[#E2B96F]/70 transition-colors flex flex-col items-center justify-center gap-2.5 cursor-pointer"
            >
              <ImagePlus className="w-9 h-9 text-[#E2B96F]" strokeWidth={1.6} />
              <span className="text-base font-semibold text-slate-100">Add Reference Design</span>
              <span className="text-xs text-slate-400">Optional · Choose one or more images</span>
            </button>
          ) : (
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#E2B96F]">
                  Add Reference Design ({references.length})
                </span>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="text-xs text-slate-200 hover:text-white cursor-pointer"
                >
                  + Add more
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {references.map((ref) => (
                  <div key={ref.id} className="relative h-28 rounded-xl overflow-hidden border border-white/15">
                    <img
                      src={ref.dataUrl}
                      alt={ref.name}
                      className="w-full h-full object-cover"
                    />
                    <button
                      type="button"
                      aria-label={`Remove ${ref.name}`}
                      onClick={() => setReferences((prev) => prev.filter((item) => item.id !== ref.id))}
                      className="absolute top-1.5 right-1.5 w-6 h-6 rounded-full bg-black/70 text-white flex items-center justify-center cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Element 3: Sleek description input box */}
        <textarea
          rows={4}
          dir="auto"
          value={description}
          onChange={(e) => {
            setDescription(e.target.value);
            if (validationError) setValidationError(null);
          }}
          placeholder="Describe the design you want to create..."
          className="w-full rounded-2xl border border-white/15 bg-[#151B26]/80 backdrop-blur-xl px-5 py-4 text-sm text-slate-100 placeholder:text-slate-400 focus:outline-none focus:border-[#E2B96F] resize-none"
        />

        {validationError && <p className="text-xs text-rose-400 text-center">{validationError}</p>}

        {/* Element 4: Single CREATE DESIGN button */}
        <button
          type="button"
          disabled={isCreating}
          onClick={handleCreateDesign}
          className="w-full py-4 px-6 rounded-2xl bg-[#E2B96F] text-[#0B0E14] text-sm font-bold tracking-wider hover:bg-[#ecc57e] disabled:opacity-60 transition-colors cursor-pointer whitespace-nowrap"
        >
          {isCreating ? stageText || 'CREATING DESIGN...' : 'CREATE DESIGN'}
        </button>
      </div>
    </main>
  );
}
