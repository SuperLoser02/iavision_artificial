# scripts/reprocess_weaponized.py
import sys
sys.path.append('.')
from data.preprocessing import VideoPreprocessor
from pathlib import Path
import numpy as np
import json

def reprocess_weaponized():
    """Reprocesa SOLO la clase weaponized."""
    
    preprocessor = VideoPreprocessor()
    
    weaponized_path = Path('data/raw/2_weaponized')
    
    if not weaponized_path.exists():
        print("❌ data/raw/2_weaponized/ no existe")
        return
    
    videos = list(weaponized_path.glob('*.mp4')) + \
             list(weaponized_path.glob('*.avi'))
    
    print(f"\n🔄 Reprocesando {len(videos)} videos de Weaponized...")
    print(f"   Con augmentation ×8 = {len(videos) * 8} samples esperados\n")
    
    from tqdm import tqdm
    
    weaponized_data = []
    
    for video in tqdm(videos, desc="Procesando weaponized"):
        try:
            # Extraer frames
            frames = preprocessor.extract_frames(video)
            
            # Original
            weaponized_data.append({
                'frames': frames,
                'label': 2,
                'class_name': 'weaponized',
                'video_name': video.name,
                'augmented': False
            })
            
            # 7 versiones aumentadas
            for rep in range(7):
                aug_frames = preprocessor.apply_augmentation(frames, 2)
                weaponized_data.append({
                    'frames': aug_frames,
                    'label': 2,
                    'class_name': 'weaponized',
                    'video_name': f"{video.stem}_aug{rep}{video.suffix}",
                    'augmented': True
                })
        
        except Exception as e:
            print(f"\n❌ Error: {video.name}: {e}")
    
    print(f"\n✅ Weaponized procesado: {len(weaponized_data)} samples")
    
    # Guardar temporalmente
    temp_path = Path('data/temp_weaponized')
    temp_path.mkdir(exist_ok=True)
    
    X_weapon = np.array([d['frames'] for d in weaponized_data], dtype=np.uint8)
    y_weapon = np.array([d['label'] for d in weaponized_data], dtype=np.int64)
    
    np.save(temp_path / 'X_weaponized.npy', X_weapon)
    np.save(temp_path / 'y_weaponized.npy', y_weapon)
    
    print(f"💾 Guardado en data/temp_weaponized/")
    print(f"   Shape: {X_weapon.shape}")
    print(f"\n⚠️  IMPORTANTE: Ahora debes combinar esto con el dataset existente")
    print(f"   O re-ejecutar el preprocesamiento completo.\n")

if __name__ == "__main__":
    reprocess_weaponized()