# scripts/classify_scvd_violence.py
import cv2
from pathlib import Path
import shutil
import os

def manual_classifier():
    """
    Herramienta para clasificar SCVD Violence en:
    - Physical Conflict (peleas mutuas)
    - Severe Violence (abusos, víctima no se defiende)
    
    Controles:
    1 - Physical Conflict
    2 - Severe Violence
    s - Skip
    q - Quit
    """
    
    # ✅ Ruta relativa desde donde ejecutas el script
    source_path = Path('../Nueva carpeta/archive (2)/SCVD/SCVD_converted/Train/Violence')
    
    # ✅ Rutas relativas (o usa rutas absolutas completas con D:\...)
    physical_dir = Path('data/raw/1_violence')
    severe_dir = Path('data/raw/2_severe_violence')
    
    # ✅ CREAR DIRECTORIOS si no existen
    physical_dir.mkdir(parents=True, exist_ok=True)
    severe_dir.mkdir(parents=True, exist_ok=True)
    
    # Verificar que source_path existe
    if not source_path.exists():
        print(f"❌ ERROR: No se encuentra la ruta: {source_path.absolute()}")
        print(f"Ruta actual de ejecución: {Path.cwd()}")
        return
    
    videos = list(source_path.glob('*.mp4')) + list(source_path.glob('*.avi'))
    
    if len(videos) == 0:
        print(f"❌ No se encontraron videos en: {source_path}")
        return
    
    print(f"\n📹 {len(videos)} videos para clasificar")
    print(f"📂 Source: {source_path.absolute()}")
    print(f"📁 Physical → {physical_dir.absolute()}")
    print(f"📁 Severe → {severe_dir.absolute()}")
    print("\nCRITERIO:")
    print("  1 - Physical Conflict: Pelea MUTUA (ambos se golpean)")
    print("  2 - Severe Violence: ABUSO (solo uno golpea, víctima no se defiende)\n")
    
    stats = {'physical': 0, 'severe': 0, 'skipped': 0}
    
    for i, video_path in enumerate(videos):
        print(f"\n[{i+1}/{len(videos)}] {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"  ⚠️ No se pudo abrir el video, saltando...")
            stats['skipped'] += 1
            continue
        
        classified = False
        
        while not classified:
            ret, frame = cap.read()
            if not ret:
                # Reiniciar video si llegó al final
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret:
                    print(f"  ⚠️ Error leyendo frames, saltando...")
                    stats['skipped'] += 1
                    break
            
            # Información en pantalla
            cv2.putText(frame, "1=Physical | 2=Severe | s=Skip | q=Quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Progress: {i+1}/{len(videos)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            cv2.imshow('Classify Video', frame)
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                # ✅ CERRAR TODO antes de salir
                cap.release()
                cv2.destroyAllWindows()
                print(f"\n✅ Clasificados: Physical={stats['physical']}, Severe={stats['severe']}, Skipped={stats['skipped']}")
                return
            
            elif key == ord('1'):
                # ✅ CERRAR el video ANTES de moverlo
                cap.release()
                cv2.destroyAllWindows()
                
                try:
                    # Usar copy en lugar de move por si hay problemas de permisos
                    target_path = physical_dir / video_path.name
                    shutil.copy2(str(video_path), str(target_path))
                    os.remove(str(video_path))  # Eliminar original después de copiar
                    print(f"  ✓ → Physical Conflict")
                    stats['physical'] += 1
                except Exception as e:
                    print(f"  ❌ Error moviendo archivo: {e}")
                    stats['skipped'] += 1
                
                classified = True
                break
            
            elif key == ord('2'):
                # ✅ CERRAR el video ANTES de moverlo
                cap.release()
                cv2.destroyAllWindows()
                
                try:
                    target_path = severe_dir / video_path.name
                    shutil.copy2(str(video_path), str(target_path))
                    os.remove(str(video_path))
                    print(f"  ✓ → Severe Violence")
                    stats['severe'] += 1
                except Exception as e:
                    print(f"  ❌ Error moviendo archivo: {e}")
                    stats['skipped'] += 1
                
                classified = True
                break
            
            elif key == ord('s'):
                cap.release()
                cv2.destroyAllWindows()
                print(f"  ⊘ Skipped")
                stats['skipped'] += 1
                classified = True
                break
        
        # Asegurar que todo esté cerrado
        if cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
    
    print(f"\n✅ COMPLETADO!")
    print(f"Physical: {stats['physical']}")
    print(f"Severe: {stats['severe']}")
    print(f"Skipped: {stats['skipped']}")

if __name__ == "__main__":
    manual_classifier()