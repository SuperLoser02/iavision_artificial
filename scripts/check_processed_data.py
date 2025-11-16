# scripts/check_processed_data.py
import numpy as np
from pathlib import Path
import json

def check_processed_dataset():
    """Verifica el dataset procesado y detecta problemas."""
    
    processed_path = Path('data/processed')
    
    print("\n" + "="*60)
    print("🔍 DIAGNÓSTICO DEL DATASET PROCESADO")
    print("="*60 + "\n")
    
    if not processed_path.exists():
        print("❌ ERROR: data/processed/ no existe")
        print("   El preprocesamiento no se completó.\n")
        return False
    
    # Verificar cada split
    for split in ['train', 'val', 'test']:
        split_path = processed_path / split
        
        print(f"\n📂 {split.upper()}:")
        
        if not split_path.exists():
            print(f"   ❌ Carpeta no existe")
            continue
        
        # Verificar archivos
        X_file = split_path / 'X.npy'
        y_file = split_path / 'y.npy'
        meta_file = split_path / 'metadata.json'
        
        if not X_file.exists():
            print(f"   ❌ X.npy no existe")
            continue
        
        if not y_file.exists():
            print(f"   ❌ y.npy no existe")
            continue
        
        # Cargar y analizar
        try:
            X = np.load(X_file)
            y = np.load(y_file)
            
            with open(meta_file, 'r') as f:
                metadata = json.load(f)
            
            print(f"   ✅ Archivos cargados correctamente")
            print(f"   📊 Total samples: {len(X)}")
            print(f"   📐 X shape: {X.shape}")
            print(f"   📐 y shape: {y.shape}")
            
            # Distribución por clase
            print(f"\n   Distribución de clases:")
            unique, counts = np.unique(y, return_counts=True)
            
            class_names = ['Normal', 'Violence', 'Weaponized']
            
            for class_idx, count in zip(unique, counts):
                percentage = count / len(y) * 100
                class_name = class_names[class_idx] if class_idx < 3 else f"Clase {class_idx}"
                print(f"      {class_name} (clase {class_idx}): {count} ({percentage:.1f}%)")
                
                # ⚠️ ALERTA si alguna clase tiene 0 samples
                if count == 0:
                    print(f"      ⚠️  PROBLEMA: {class_name} no tiene samples!")
            
            # Verificar si falta weaponized
            if 2 not in unique:
                print(f"\n   ❌ ERROR CRÍTICO: Weaponized (clase 2) NO está en {split}")
                print(f"      Esto significa que no se procesó correctamente.")
                return False
            
            # Verificar proporciones esperadas
            weaponized_count = counts[list(unique).index(2)] if 2 in unique else 0
            expected_weaponized = len(y) * 0.25  # Debería ser ~25% con augmentation
            
            if weaponized_count < expected_weaponized * 0.5:  # Menos de la mitad esperada
                print(f"\n   ⚠️  ADVERTENCIA: Weaponized tiene muy pocos samples")
                print(f"      Esperado: ~{expected_weaponized:.0f}")
                print(f"      Real: {weaponized_count}")
                print(f"      Probablemente hubo un error en el preprocesamiento")
        
        except Exception as e:
            print(f"   ❌ Error al cargar archivos: {e}")
            continue
    
    print("\n" + "="*60)
    print("FIN DEL DIAGNÓSTICO")
    print("="*60 + "\n")
    
    return True

if __name__ == "__main__":
    check_processed_dataset()