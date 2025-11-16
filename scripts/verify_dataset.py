# scripts/verify_dataset.py
from pathlib import Path
import cv2
import random

def verify_raw_dataset():
    """Verifica que los videos en data/raw/ se puedan leer."""
    
    print("\n" + "="*60)
    print("🔍 VERIFICACIÓN DEL DATASET RAW")
    print("="*60 + "\n")
    
    raw_path = Path('data/raw')
    classes = ['0_normal', '1_violence', '2_weaponized']
    
    all_ok = True
    
    for class_dir in classes:
        class_path = raw_path / class_dir
        
        if not class_path.exists():
            print(f"❌ {class_path}: Carpeta no existe")
            all_ok = False
            continue
        
        videos = list(class_path.glob('*.mp4')) + \
                list(class_path.glob('*.avi')) 
        
        print(f"📁 {class_dir}:")
        print(f"   Videos encontrados: {len(videos)}")
        
        if len(videos) == 0:
            print(f"   ⚠️  Advertencia: No hay videos")
            continue
        
        # Probar 3 videos aleatorios
        sample = random.sample(videos, min(3, len(videos)))
        
        for video in sample:
            cap = cv2.VideoCapture(str(video))
            
            if not cap.isOpened():
                print(f"   ❌ No se puede abrir: {video.name}")
                all_ok = False
            else:
                ret, frame = cap.read()
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                if not ret or total_frames == 0:
                    print(f"   ❌ Video corrupto: {video.name}")
                    all_ok = False
                else:
                    print(f"   ✅ OK: {video.name} ({total_frames} frames)")
            
            cap.release()
        
        print()
    
    if all_ok:
        print("✅ Todos los videos verificados correctamente\n")
    else:
        print("⚠️  Algunos videos tienen problemas. Revisa los errores arriba.\n")
    
    return all_ok

if __name__ == "__main__":
    verify_raw_dataset()