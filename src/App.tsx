import { useState } from 'react';
import { Backdrop3DCanvas } from './components/Backdrop3DCanvas';
import { ModelSetupScreen } from './components/ModelSetupScreen';
import { DesignStudioScreen } from './components/DesignStudioScreen';

export default function App() {
  const [modelsReady, setModelsReady] = useState<boolean>(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get('autostart') === '1') return true;
    try {
      return localStorage.getItem('artix_models_verified_v1') === 'true';
    } catch {
      return false;
    }
  });
  const [heavyComputeActive, setHeavyComputeActive] = useState(false);

  return (
    <div className="relative min-h-screen bg-[#0B0E14] text-[#F8FAFC] overflow-x-hidden">
      <Backdrop3DCanvas paused={heavyComputeActive} scaleFactor={0.85} />

      {!modelsReady ? (
        <ModelSetupScreen onComplete={() => setModelsReady(true)} />
      ) : (
        <DesignStudioScreen onComputeActiveChange={setHeavyComputeActive} />
      )}
    </div>
  );
}
