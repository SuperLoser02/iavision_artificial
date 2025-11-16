# scripts/check_all_raw.py
from pathlib import Path

def check_all_raw_folders():
    """Verifica las 3 carpetas de data/raw/"""
    
    raw_path = Path('data/raw')
    
    folders = {
        '0_normal': 1200,
        '1_violence': 1195,
        '2_weaponized': 100
    }
    
    print("\n" + "="*60)
    print("🔍 VERIFICACIÓN DE data/raw/")
    print("="*60 + "\n")
    
    all_ok = True
    
    for folder, expected in folders.items():
        folder_path = raw_path / folder
        
        if not folder_path.exists():
            print(f"❌ {folder}: NO EXISTE")
            all_ok = False
            continue
        
        videos = list(folder_path.glob('*.mp4')) + \
                list(folder_path.glob('*.avi')) + \
                list(folder_path.glob('*.mkv'))
        
        count = len(videos)
        status = "✅" if count > 0 else "❌"
        
        print(f"{status} {folder}:")
        print(f"   Esperados: ~{expected}")
        print(f"   Encontrados: {count}")
        
        if count == 0:
            print(f"   ⚠️  VACÍO - Debes copiar videos aquí")
            all_ok = False
        elif count < expected * 0.5:
            print(f"   ⚠️  Menos de la mitad esperada")
        
        print()
    
    if not all_ok:
        print("❌ HAY PROBLEMAS - Revisa las carpetas arriba\n")
    else:
        print("✅ Todas las carpetas tienen videos\n")
    
    return all_ok

if __name__ == "__main__":
    check_all_raw_folders()