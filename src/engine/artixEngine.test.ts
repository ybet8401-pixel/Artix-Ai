import test from 'node:test';
import assert from 'node:assert/strict';
import {
  VERIFIED_MODEL_MANIFEST,
  evaluateCapabilities,
  createNewDesignDocument,
  planActionFromCommand,
  applyActionCommand,
  containsArabic,
} from './artixEngine';

test('model manifest defines exactly 3 pinned Hugging Face models with 64-char SHA-256 hashes', () => {
  assert.equal(VERIFIED_MODEL_MANIFEST.length, 3);
  for (const model of VERIFIED_MODEL_MANIFEST) {
    assert.ok(model.files.length > 0);
    assert.ok(model.totalBytes > 0);
    for (const file of model.files) {
      assert.ok(file.downloadUrl.startsWith('https://huggingface.co/'));
      assert.equal(file.sha256.length, 64);
      assert.ok(file.sizeBytes > 0);
    }
  }
});

test('device capability evaluator enforces RAM and ARM64 gates for local diffusion', () => {
  const lowEnd = evaluateCapabilities({
    totalRamMb: 4096,
    availableRamMb: 1500,
    freeStorageMb: 10000,
    primaryAbi: 'arm64-v8a',
    isArm64: true,
    gpuRenderer: 'Adreno 619',
  });
  assert.equal(lowEnd.canRunLocalImageGeneration, false);
  assert.equal(lowEnd.recommendedMode, 'LOW_MEMORY');
  assert.ok(lowEnd.imageGenerationIncompatibilityReason);

  const highEnd = evaluateCapabilities({
    totalRamMb: 12288,
    availableRamMb: 6000,
    freeStorageMb: 32000,
    primaryAbi: 'arm64-v8a',
    isArm64: true,
    gpuRenderer: 'Adreno 750',
  });
  assert.equal(highEnd.canRunLocalImageGeneration, true);
  assert.equal(highEnd.recommendedMode, 'HIGH_PERFORMANCE');
});

test('document engine mutates only target logo layer and preserves Arabic Tashkeel text', () => {
  const headline = 'تَصْمِيمٌ إِبْدَاعِيٌّ مُلْهِمٌ';
  const doc = createNewDesignDocument({
    title: 'مشروع اختباري',
    prompt: 'Warm dark studio product scene',
    headlineText: headline,
    preset: 'INSTAGRAM_POST',
    languageCode: 'ar',
  });

  const logoBefore = doc.layers.find((l) => l.type === 'LOGO')!;
  const textBefore = doc.layers.find((l) => l.type === 'TEXT')!;
  assert.equal(containsArabic(headline), true);
  assert.equal(textBefore.isRtl, true);

  const action = planActionFromCommand('كبّر الشعار', doc, null);
  assert.equal(action.action, 'UPDATE_LAYER');
  assert.equal(action.layer_id, logoBefore.id);

  const nextDoc = applyActionCommand(doc, action);
  const logoAfter = nextDoc.layers.find((l) => l.type === 'LOGO')!;
  const textAfter = nextDoc.layers.find((l) => l.type === 'TEXT')!;

  assert.ok(logoAfter.width > logoBefore.width);
  assert.equal(textAfter.textContent, headline);
  assert.equal(textAfter.x, textBefore.x);
});
