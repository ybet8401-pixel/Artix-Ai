export type ModelId = 'SMOL_VLM_256M' | 'QWEN3_0_6B_INT4' | 'TINY_SD_FP16';

export type OperatingMode = 'LOW_MEMORY' | 'BALANCED' | 'HIGH_PERFORMANCE';

export type LayerType =
  | 'BACKGROUND'
  | 'IMAGE'
  | 'TEXT'
  | 'LOGO'
  | 'SHAPE'
  | 'DECORATIVE_ELEMENT'
  | 'GRADIENT'
  | 'SHADOW'
  | 'MASK';

export type DesignPresetKey =
  | 'INSTAGRAM_POST'
  | 'INSTAGRAM_STORY'
  | 'FACEBOOK_POST'
  | 'TIKTOK_COVER'
  | 'YOUTUBE_THUMBNAIL'
  | 'CUSTOM';

export interface ModelArtifactFile {
  relativePath: string;
  downloadUrl: string;
  sizeBytes: number;
  sha256: string;
}

export interface ModelSpec {
  id: ModelId;
  displayName: string;
  role: string;
  repository: string;
  pinnedRevision: string;
  license: string;
  runtime: string;
  minDeviceRamMb: number;
  files: ModelArtifactFile[];
  totalBytes: number;
}

export interface DeviceEvalInput {
  totalRamMb: number;
  availableRamMb: number;
  freeStorageMb: number;
  primaryAbi: string;
  isArm64: boolean;
  gpuRenderer: string;
}

export interface DeviceCapabilities {
  totalRamMb: number;
  availableRamMb: number;
  freeStorageMb: number;
  primaryAbi: string;
  isArm64: boolean;
  gpuRenderer: string;
  recommendedMode: OperatingMode;
  canRunLocalImageGeneration: boolean;
  imageGenerationIncompatibilityReason: string | null;
  recommendedDiffusionResolution: number;
  maxBackdropScale: number;
}

export interface DesignLayer {
  id: string;
  type: LayerType;
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  rotation: number;
  opacity: number;
  visible: boolean;
  zIndex: number;
  textContent?: string;
  textColorHex?: string;
  fontSizeSp?: number;
  isRtl: boolean;
  fillColorHex?: string;
  gradientEndHex?: string;
  assetDataUrl?: string;
  cornerRadius: number;
}

export interface StyleProfile {
  paletteHex: string[];
  typographyMood: string;
  lightingPromptHint: string;
  backgroundHex: string;
  recommendedTextHex: string;
}

export interface ReferenceDesignAnalysis {
  aspectRatio: string;
  palette: {
    dominantBackground: string;
    secondarySurface: string;
    accentPrimary: string;
    accentSecondary: string;
  };
  composition: {
    layoutStyle: string;
    lightingMood: string;
    contrastLevel: string;
    shadowDepth: number;
  };
  detectedRegions: Array<{
    role: string;
    xRatio: number;
    yRatio: number;
    widthRatio: number;
    heightRatio: number;
  }>;
  styleProfile: StyleProfile;
}

export interface DesignDocument {
  id: string;
  title: string;
  preset: DesignPresetKey;
  canvasWidth: number;
  canvasHeight: number;
  prompt: string;
  languageCode: 'ar' | 'en' | 'fr';
  styleProfile?: StyleProfile;
  layers: DesignLayer[];
  updatedAtEpochMs: number;
}

export interface ActionCommand {
  action: 'UPDATE_LAYER' | 'DELETE_LAYER' | 'REGENERATE_LAYER';
  layer_id: string;
  property: string;
  old_value: string;
  new_value: string;
}

export const DESIGN_PRESETS: Record<DesignPresetKey, { label: string; width: number; height: number }> = {
  INSTAGRAM_POST: { label: 'Instagram Post', width: 1080, height: 1080 },
  INSTAGRAM_STORY: { label: 'Instagram Story', width: 1080, height: 1920 },
  FACEBOOK_POST: { label: 'Facebook Post', width: 1200, height: 630 },
  TIKTOK_COVER: { label: 'TikTok Cover', width: 1080, height: 1920 },
  YOUTUBE_THUMBNAIL: { label: 'YouTube Thumbnail', width: 1280, height: 720 },
  CUSTOM: { label: 'Custom Dimensions', width: 1080, height: 1080 },
};

const SMOL_VLM_FILES: ModelArtifactFile[] = [
  {
    relativePath: 'onnx/vision_encoder_q4.onnx',
    downloadUrl:
      'https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/onnx/vision_encoder_q4.onnx',
    sizeBytes: 63784987,
    sha256: '95814e6629ec465e7cf98a44edcee67abc06d41faa0d1acc410cf8a956cab488',
  },
  {
    relativePath: 'onnx/embed_tokens_int8.onnx',
    downloadUrl:
      'https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/onnx/embed_tokens_int8.onnx',
    sizeBytes: 28385824,
    sha256: '4b919b829fe2bf225e42431230c56891116f0149e5170e36c99bcc0cfae0d2ef',
  },
  {
    relativePath: 'onnx/decoder_model_merged_q4.onnx',
    downloadUrl:
      'https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/onnx/decoder_model_merged_q4.onnx',
    sizeBytes: 86562901,
    sha256: 'e3fd81130e30715580cf148398e48e2925b6219bff75e17d2a77add35a363f65',
  },
  {
    relativePath: 'tokenizer.json',
    downloadUrl:
      'https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/tokenizer.json',
    sizeBytes: 3548256,
    sha256: '5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a',
  },
  {
    relativePath: 'config.json',
    downloadUrl:
      'https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/config.json',
    sizeBytes: 7353,
    sha256: 'b70fb4bfde88df9eeebc9d8ff523733b8bf70d6c9b06c610325960e06ae9db52',
  },
];

const QWEN3_FILES: ModelArtifactFile[] = [
  {
    relativePath: 'Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm',
    downloadUrl:
      'https://huggingface.co/litert-community/Qwen3-0.6B/resolve/8d42ab5f1db14cad987fac57aeb17d070f9e180d/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm',
    sizeBytes: 343490560,
    sha256: 'bf1aba9ce8d963124407353c6aa4cbf72eba78db21ae133de983eac672ce83e0',
  },
];

const TINY_SD_FILES: ModelArtifactFile[] = [
  {
    relativePath: 'text_encoder/model.onnx',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/text_encoder/model.onnx',
    sizeBytes: 246368629,
    sha256: '10ee490937f4971fb2f34a9c3773153756afe456d5b8e5132918371e60e5b861',
  },
  {
    relativePath: 'unet/model.onnx',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/unet/model.onnx',
    sizeBytes: 647372306,
    sha256: '1a6b80f6bc772314ae62dce60f610b2d0ec2abb3f42b8074600228698e46ae44',
  },
  {
    relativePath: 'vae_decoder/model.onnx',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/vae_decoder/model.onnx',
    sizeBytes: 99093889,
    sha256: '8c041386f53d56f4b8b58e8c116d2b77687e1b533419e754c4c7e44d39fae273',
  },
  {
    relativePath: 'vae_encoder/model.onnx',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/vae_encoder/model.onnx',
    sizeBytes: 68430178,
    sha256: '1aa67309d6492f40628d8d27a0954c225c322da0050a0449ecfbfcc97d0a06a7',
  },
  {
    relativePath: 'tokenizer/vocab.json',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/tokenizer/vocab.json',
    sizeBytes: 1059962,
    sha256: 'e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349',
  },
  {
    relativePath: 'tokenizer/merges.txt',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/tokenizer/merges.txt',
    sizeBytes: 524619,
    sha256: '9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a',
  },
  {
    relativePath: 'scheduler/scheduler_config.json',
    downloadUrl:
      'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/scheduler/scheduler_config.json',
    sizeBytes: 911,
    sha256: 'afa874e7e383bbdfb716ccfb7073e1ebd873ab7b742f425f8f06f43abb15752c',
  },
];

export const VERIFIED_MODEL_MANIFEST: ModelSpec[] = [
  {
    id: 'SMOL_VLM_256M',
    displayName: 'SmolVLM-256M-Instruct (ONNX Q4/INT8)',
    role: 'Reference Image Analysis & Style Profile JSON',
    repository: 'HuggingFaceTB/SmolVLM-256M-Instruct',
    pinnedRevision: 'd039ab0d4b9311b617e8ffec1d06c8464364aeb3',
    license: 'Apache-2.0',
    runtime: 'ONNX Runtime Mobile 1.24.3',
    minDeviceRamMb: 3072,
    files: SMOL_VLM_FILES,
    totalBytes: SMOL_VLM_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  },
  {
    id: 'QWEN3_0_6B_INT4',
    displayName: 'Qwen3-0.6B INT4 (LiteRT-LM)',
    role: 'Conversational Layout Planner & Action JSON',
    repository: 'litert-community/Qwen3-0.6B',
    pinnedRevision: '8d42ab5f1db14cad987fac57aeb17d070f9e180d',
    license: 'Apache-2.0',
    runtime: 'LiteRT-LM 0.20.1',
    minDeviceRamMb: 3072,
    files: QWEN3_FILES,
    totalBytes: QWEN3_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  },
  {
    id: 'TINY_SD_FP16',
    displayName: 'Tiny-SD FP16 ONNX (Txt2Img + Img2Img)',
    role: 'On-Device Diffusion Background & Element Generator',
    repository: 'RanaLLC/tiny-sd-onnx-fp16',
    pinnedRevision: '2ceee652906dc5382f069977672b3f2eb41e5ae6',
    license: 'CreativeML OpenRAIL-M',
    runtime: 'ONNX Runtime Mobile 1.24.3',
    minDeviceRamMb: 5500,
    files: TINY_SD_FILES,
    totalBytes: TINY_SD_FILES.reduce((sum, f) => sum + f.sizeBytes, 0),
  },
];

export function evaluateCapabilities(input: DeviceEvalInput): DeviceCapabilities {
  const requiredStorageMb = 2250;
  const canRunDiffusion = input.isArm64 && input.totalRamMb >= 5500 && input.freeStorageMb >= requiredStorageMb;
  let incompatibilityReason: string | null = null;
  if (!input.isArm64) {
    incompatibilityReason = `Local diffusion requires ARM64 (arm64-v8a) ABI; detected ${input.primaryAbi}.`;
  } else if (input.totalRamMb < 5500) {
    incompatibilityReason = `Insufficient RAM (${input.totalRamMb} MB). Local Tiny-SD FP16 requires >= 5500 MB total RAM.`;
  } else if (input.freeStorageMb < requiredStorageMb) {
    incompatibilityReason = `Insufficient free storage (${input.freeStorageMb} MB). Requires >= ${requiredStorageMb} MB.`;
  }

  let mode: OperatingMode = 'BALANCED';
  if (input.totalRamMb < 5500 || input.availableRamMb < 2200) {
    mode = 'LOW_MEMORY';
  } else if (input.totalRamMb >= 9500 && input.availableRamMb >= 4000) {
    mode = 'HIGH_PERFORMANCE';
  }

  const diffusionRes = mode === 'LOW_MEMORY' ? 384 : 512;
  const maxBackdropScale = mode === 'LOW_MEMORY' ? 0.6 : mode === 'BALANCED' ? 0.85 : 1.0;

  return {
    ...input,
    recommendedMode: mode,
    canRunLocalImageGeneration: canRunDiffusion,
    imageGenerationIncompatibilityReason: incompatibilityReason,
    recommendedDiffusionResolution: diffusionRes,
    maxBackdropScale,
  };
}

export function containsArabic(text: string): boolean {
  return /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/.test(text);
}

export function createNewDesignDocument(params: {
  title: string;
  prompt: string;
  headlineText: string;
  preset: DesignPresetKey;
  customWidth?: number;
  customHeight?: number;
  languageCode?: 'ar' | 'en' | 'fr';
  referenceAnalysis?: ReferenceDesignAnalysis | null;
}): DesignDocument {
  const base = DESIGN_PRESETS[params.preset];
  const w = params.preset === 'CUSTOM' ? Math.max(256, Math.min(4096, params.customWidth ?? 1080)) : base.width;
  const h = params.preset === 'CUSTOM' ? Math.max(256, Math.min(4096, params.customHeight ?? 1080)) : base.height;

  const style = params.referenceAnalysis?.styleProfile;
  const bgHex = style?.backgroundHex ?? '#0F172A';
  const accentHex = style?.paletteHex?.[2] ?? '#E2B96F';
  const textHex = style?.recommendedTextHex ?? '#F8FAFC';

  const layers: DesignLayer[] = [
    {
      id: 'layer_bg',
      type: 'BACKGROUND',
      name: 'Background',
      x: 0,
      y: 0,
      width: w,
      height: h,
      rotation: 0,
      opacity: 1,
      visible: true,
      zIndex: 0,
      isRtl: false,
      fillColorHex: bgHex,
      cornerRadius: 0,
    },
    {
      id: 'layer_gradient',
      type: 'GRADIENT',
      name: 'Ambient Gradient',
      x: 0,
      y: 0,
      width: w,
      height: h,
      rotation: 0,
      opacity: 0.55,
      visible: true,
      zIndex: 1,
      isRtl: false,
      fillColorHex: '#1E293B',
      gradientEndHex: bgHex,
      cornerRadius: 0,
    },
    {
      id: 'layer_decor_accent',
      type: 'DECORATIVE_ELEMENT',
      name: 'Accent Bar',
      x: Math.round(w * 0.08),
      y: Math.round(h * 0.09),
      width: Math.round(w * 0.18),
      height: 12,
      rotation: 0,
      opacity: 1,
      visible: true,
      zIndex: 2,
      isRtl: false,
      fillColorHex: accentHex,
      cornerRadius: 6,
    },
    {
      id: 'layer_subject',
      type: 'SHAPE',
      name: 'Focal Stage',
      x: Math.round(w * 0.14),
      y: Math.round(h * 0.34),
      width: Math.round(w * 0.72),
      height: Math.round(h * 0.42),
      rotation: 0,
      opacity: 0.92,
      visible: true,
      zIndex: 3,
      isRtl: false,
      fillColorHex: style?.paletteHex?.[1] ?? '#1E293B',
      cornerRadius: 24,
    },
    {
      id: 'layer_headline',
      type: 'TEXT',
      name: 'Headline',
      x: Math.round(w * 0.08),
      y: Math.round(h * 0.13),
      width: Math.round(w * 0.84),
      height: Math.round(h * 0.18),
      rotation: 0,
      opacity: 1,
      visible: true,
      zIndex: 4,
      textContent: params.headlineText,
      textColorHex: textHex,
      fontSizeSp: Math.max(30, Math.min(90, Math.round(w * 0.055))),
      isRtl: (params.languageCode ?? 'ar') === 'ar' || containsArabic(params.headlineText),
      cornerRadius: 0,
    },
    {
      id: 'layer_logo',
      type: 'LOGO',
      name: 'Brand Logo',
      x: Math.round(w * 0.08),
      y: Math.round(h * 0.78),
      width: Math.round(w * 0.14),
      height: Math.round(w * 0.14),
      rotation: 0,
      opacity: 1,
      visible: true,
      zIndex: 5,
      isRtl: false,
      fillColorHex: accentHex,
      textContent: 'ARTIX',
      textColorHex: '#0B0E14',
      cornerRadius: 20,
    },
  ];

  return {
    id: `proj_${Date.now()}`,
    title: params.title,
    preset: params.preset,
    canvasWidth: w,
    canvasHeight: h,
    prompt: params.prompt,
    languageCode: params.languageCode ?? 'ar',
    styleProfile: style,
    layers,
    updatedAtEpochMs: Date.now(),
  };
}

export function planActionFromCommand(
  commandText: string,
  document: DesignDocument,
  selectedLayerId: string | null
): ActionCommand {
  const lower = commandText.toLowerCase();
  const logo = document.layers.find((l) => l.type === 'LOGO');
  const bg = document.layers.find((l) => l.type === 'BACKGROUND');
  const textLayer = document.layers.find((l) => l.type === 'TEXT');
  const focal = document.layers.find((l) => l.id === 'layer_subject' || l.type === 'IMAGE' || l.type === 'SHAPE');
  const selected = document.layers.find((l) => l.id === selectedLayerId);

  if (lower.includes('احذف') || lower.includes('delete') || lower.includes('remove')) {
    const target = selected ?? focal ?? document.layers[document.layers.length - 1];
    return {
      action: 'DELETE_LAYER',
      layer_id: target?.id ?? '',
      property: 'visible',
      old_value: 'true',
      new_value: 'false',
    };
  }

  if (lower.includes('كبّر الشعار') || lower.includes('كبر الشعار') || lower.includes('enlarge logo') || lower.includes('bigger logo')) {
    const target = logo ?? selected ?? document.layers[0];
    return {
      action: 'UPDATE_LAYER',
      layer_id: target.id,
      property: 'size',
      old_value: `${target.width}x${target.height}`,
      new_value: `${Math.round(target.width * 1.25)}x${Math.round(target.height * 1.25)}`,
    };
  }

  if (lower.includes('زرقاء') || lower.includes('أزرق') || lower.includes('blue')) {
    const target = bg ?? selected ?? document.layers[0];
    return {
      action: 'UPDATE_LAYER',
      layer_id: target.id,
      property: 'color',
      old_value: target.fillColorHex ?? '#0F172A',
      new_value: '#1D4ED8',
    };
  }

  if (lower.includes('يمين') || lower.includes('right')) {
    const target = selected ?? focal ?? document.layers[0];
    return {
      action: 'UPDATE_LAYER',
      layer_id: target.id,
      property: 'x',
      old_value: String(target.x),
      new_value: String(target.x + 80),
    };
  }

  if (lower.includes('غيّر العنوان') || lower.includes('غير العنوان') || lower.includes('change title')) {
    const target = textLayer ?? selected ?? document.layers[0];
    const nextTitle = commandText.replace(/^(غيّر العنوان إلى|غير العنوان إلى|change title to)\s*/i, '').trim() || 'عُنْوَانٌ جَدِيدٌ مُتَنَاسِقٌ';
    return {
      action: 'UPDATE_LAYER',
      layer_id: target.id,
      property: 'text',
      old_value: target.textContent ?? '',
      new_value: nextTitle,
    };
  }

  const target = selected ?? focal ?? document.layers[0];
  return {
    action: 'UPDATE_LAYER',
    layer_id: target?.id ?? '',
    property: 'professional_polish',
    old_value: 'standard',
    new_value: 'enhanced',
  };
}

export function applyActionCommand(document: DesignDocument, command: ActionCommand): DesignDocument {
  if (command.action === 'DELETE_LAYER') {
    return {
      ...document,
      layers: document.layers.filter((l) => l.id !== command.layer_id),
      updatedAtEpochMs: Date.now(),
    };
  }

  return {
    ...document,
    layers: document.layers.map((layer) => {
      if (layer.id !== command.layer_id) return layer;
      const prop = command.property.toLowerCase();
      if (prop === 'x') return { ...layer, x: Number(command.new_value) || layer.x };
      if (prop === 'y') return { ...layer, y: Number(command.new_value) || layer.y };
      if (prop === 'size') {
        const [wStr, hStr] = command.new_value.toLowerCase().split('x');
        const nextW = Math.max(24, Number(wStr) || layer.width * 1.25);
        const nextH = Math.max(24, Number(hStr) || layer.height * 1.25);
        return {
          ...layer,
          width: nextW,
          height: nextH,
          x: Math.min(layer.x, Math.max(0, document.canvasWidth - nextW - 24)),
          y: Math.min(layer.y, Math.max(0, document.canvasHeight - nextH - 24)),
        };
      }
      if (prop === 'scale') {
        const factor = Math.max(0.2, Math.min(4, Number(command.new_value) || 1.25));
        const nextW = Math.round(layer.width * factor);
        const nextH = Math.round(layer.height * factor);
        return {
          ...layer,
          width: nextW,
          height: nextH,
          x: Math.min(layer.x, Math.max(0, document.canvasWidth - nextW - 24)),
          y: Math.min(layer.y, Math.max(0, document.canvasHeight - nextH - 24)),
        };
      }
      if (prop === 'color') {
        return layer.type === 'TEXT'
          ? { ...layer, textColorHex: command.new_value }
          : { ...layer, fillColorHex: command.new_value };
      }
      if (prop === 'text') {
        return {
          ...layer,
          textContent: command.new_value,
          isRtl: containsArabic(command.new_value) || layer.isRtl,
        };
      }
      if (prop === 'professional_polish') {
        return { ...layer, cornerRadius: Math.max(layer.cornerRadius, 28), opacity: 0.96 };
      }
      return layer;
    }),
    updatedAtEpochMs: Date.now(),
  };
}
