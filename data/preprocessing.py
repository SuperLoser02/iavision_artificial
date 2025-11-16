# data/preprocessing.py
import cv2
import numpy as np
from pathlib import Path
import json
import yaml
from tqdm import tqdm
import albumentations as A
from sklearn.model_selection import train_test_split
import gc  
import warnings
warnings.filterwarnings('ignore')

class VideoPreprocessor:
    """
    Preprocesador de videos para el dataset de detección de violencia.
    Extrae frames, aplica augmentation y crea splits train/val/test.
    """
    
    def __init__(self, config_path='config/config.yaml'):
        print("🔧 Inicializando VideoPreprocessor...")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.frame_count = self.config['video']['frame_count']
        self.img_size = self.config['video']['img_size']
        
        # Configurar augmentation por clase
        self.augmentations = {
            0: self._get_augmentation('light'),
            1: self._get_augmentation('medium'),
            2: self._get_augmentation('critical')
        }
        
        self.repetitions = {
            0: self.config['augmentation']['normal']['repetitions'],
            1: self.config['augmentation']['violence']['repetitions'],
            2: self.config['augmentation']['weaponized']['repetitions']
        }
        
        print(f"Configuración cargada:")
        print(f"   - Frames por video: {self.frame_count}")
        print(f"   - Tamaño de imagen: {self.img_size}x{self.img_size}")
        print(f"   - Repeticiones: {self.repetitions}")
    
    def _get_augmentation(self, level):
        """Crea pipeline de augmentation según el nivel."""
        if level == 'light':
            return A.Compose([
                A.HorizontalFlip(p=0.3),
                A.RandomBrightnessContrast(
                    brightness_limit=0.1, 
                    contrast_limit=0.1, 
                    p=0.3
                )
            ])
        
        elif level == 'medium':
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, 
                    contrast_limit=0.2, 
                    p=0.5
                ),
                A.Rotate(limit=5, p=0.3),
                A.GaussNoise(var_limit=(10, 30), p=0.3)
            ])
        
        elif level == 'critical':
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.3, 
                    contrast_limit=0.3, 
                    p=0.8
                ),
                A.Rotate(limit=10, p=0.5),
                A.GaussNoise(var_limit=(10, 50), p=0.5),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5),
                A.Blur(blur_limit=3, p=0.4),
                A.CoarseDropout(
                    max_holes=8, 
                    max_height=16, 
                    max_width=16, 
                    p=0.3
                )
            ])
    
    def extract_frames(self, video_path):
        """
        Extrae frames uniformemente espaciados de un video.
        VERSIÓN ROBUSTA: Maneja videos corruptos o con metadata incorrecta.
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        # Intentar obtener total de frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # ⭐ SI EL CONTADOR ES INVÁLIDO, CONTAR MANUALMENTE
        if total_frames <= 0 or total_frames > 100000:
            print(f"      ⚠️ Contador inválido ({total_frames}), contando manualmente...")
            total_frames = 0
            temp_cap = cv2.VideoCapture(str(video_path))
            while True:
                ret, _ = temp_cap.read()
                if not ret:
                    break
                total_frames += 1
            temp_cap.release()
            
            if total_frames == 0:
                cap.release()
                raise ValueError(f"Video vacío: {video_path}")
            
            print(f"      ✓ Frames reales: {total_frames}")
        
        # Calcular índices para extraer
        if total_frames <= self.frame_count:
            # Video corto: usar todos + repetir último
            indices = list(range(total_frames))
            indices += [total_frames - 1] * (self.frame_count - total_frames)
        else:
            # Video normal: espaciar uniformemente
            indices = np.linspace(0, total_frames - 1, self.frame_count, dtype=np.int32)
        
        # Extraer frames
        frames = []
        last_valid_frame = None
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            
            if ret and frame is not None and frame.size > 0:
                # Redimensionar y convertir
                try:
                    frame = cv2.resize(frame, (self.img_size, self.img_size))
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame)
                    last_valid_frame = frame
                except Exception as e:
                    # Error al procesar frame
                    if last_valid_frame is not None:
                        frames.append(last_valid_frame.copy())
                    else:
                        frames.append(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8))
            else:
                # Frame no se pudo leer
                if last_valid_frame is not None:
                    frames.append(last_valid_frame.copy())
                else:
                    frames.append(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8))
        
        cap.release()
        
        # Verificar que tengamos exactamente frame_count frames
        while len(frames) < self.frame_count:
            if len(frames) > 0:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8))
        
        frames = frames[:self.frame_count]  # Truncar si hay de más
        
        return np.array(frames)
    
    def apply_augmentation(self, frames, class_idx):
        """
        Aplica augmentation a una secuencia de frames.
        Usa la misma seed para todos los frames (coherencia temporal).
        
        Args:
            frames: Array de shape (T, H, W, C)
            class_idx: Índice de la clase
            
        Returns:
            Array aumentado con la misma forma
        """
        aug = self.augmentations[class_idx]
        
        # Seed común para mantener coherencia temporal
        seed = np.random.randint(0, 2**32 - 1)
        
        augmented_frames = []
        for frame in frames:
            np.random.seed(seed)
            augmented = aug(image=frame)['image']
            augmented_frames.append(augmented)
        
        return np.array(augmented_frames)
    
    def process_dataset(self):
        """
        Procesa todo el dataset:
        1. Extrae frames de cada video
        2. Aplica augmentation según la clase
        3. Crea splits train/val/test
        4. Guarda todo en data/processed/
        """

        
        raw_path = Path(self.config['data']['raw_path'])
        processed_path = Path(self.config['data']['processed_path'])
        processed_path.mkdir(parents=True, exist_ok=True)
        
        temp_path = processed_path / 'temp'
        temp_path.mkdir(exist_ok=True)
        
        class_dirs = ['0_normal', '1_violence', '2_weaponized']
        class_names = self.config['classes']['names']
        
        print("\n" + "="*60)
        print("PROCESANDO DATASET POR CLASES (Optimizado para RAM)")
        print("="*60 + "\n")
        
        # ⭐ PROCESAR CADA CLASE POR SEPARADO
        for class_idx, class_dir in enumerate(class_dirs):
            class_path = raw_path / class_dir
            class_name = class_names[class_idx]
            
            if not class_path.exists():
                print(f"⚠️ {class_path} no existe, saltando...")
                continue
            
            videos = list(class_path.glob('*.mp4')) + \
                    list(class_path.glob('*.avi')) + \
                    list(class_path.glob('*.mkv'))
            
            reps = self.repetitions[class_idx]
            
            print(f"\n📁 Procesando: {class_name} (Clase {class_idx})")
            print(f"   Videos: {len(videos)} × {reps} = {len(videos) * reps} samples")
            
            class_data = []
            
            for video in tqdm(videos, desc=f"   {class_name}"):
                try:
                    frames = self.extract_frames(video)
                    
                    # Original
                    class_data.append({
                        'frames': frames,
                        'label': class_idx,
                        'class_name': class_name,
                        'video_name': video.name,
                        'augmented': False
                    })
                    
                    # Augmentadas
                    for rep in range(reps - 1):
                        aug_frames = self.apply_augmentation(frames, class_idx)
                        class_data.append({
                            'frames': aug_frames,
                            'label': class_idx,
                            'class_name': class_name,
                            'video_name': f"{video.stem}_aug{rep}{video.suffix}",
                            'augmented': True
                        })
                
                except Exception as e:
                    print(f"\n   ❌ Error: {video.name}: {e}")
                    continue
            
            # Guardar esta clase temporalmente
            print(f"   💾 Guardando {len(class_data)} samples...")
            
            X_class = np.array([d['frames'] for d in class_data], dtype=np.uint8)
            y_class = np.array([d['label'] for d in class_data], dtype=np.int64)
            meta_class = [{
                'class_name': d['class_name'],
                'video_name': d['video_name'],
                'augmented': d['augmented']
            } for d in class_data]
            
            np.save(temp_path / f'X_class_{class_idx}.npy', X_class)
            np.save(temp_path / f'y_class_{class_idx}.npy', y_class)
            
            with open(temp_path / f'meta_class_{class_idx}.json', 'w') as f:
                json.dump(meta_class, f)
            
            print(f"   ✅ Guardado: {X_class.shape}")
            
            # Liberar memoria
            del class_data, X_class, y_class, meta_class
            gc.collect()
        
        # ⭐ COMBINAR TODAS LAS CLASES
        print("\n🔄 Combinando todas las clases...")
        
        all_X = []
        all_y = []
        all_meta = []
        
        for class_idx in range(len(class_dirs)):
            X_file = temp_path / f'X_class_{class_idx}.npy'
            y_file = temp_path / f'y_class_{class_idx}.npy'
            meta_file = temp_path / f'meta_class_{class_idx}.json'
            
            if X_file.exists():
                X = np.load(X_file)
                y = np.load(y_file)
                
                with open(meta_file, 'r') as f:
                    meta = json.load(f)
                
                all_X.append(X)
                all_y.append(y)
                all_meta.extend(meta)
                
                print(f"   Clase {class_idx}: {X.shape[0]} samples")
        
        X = np.concatenate(all_X, axis=0)
        y = np.concatenate(all_y, axis=0)
        
        del all_X, all_y
        gc.collect()
        
        print(f"\n✅ Total combinado: {X.shape}")
        
        # ⭐ CREAR SPLITS
        print("\n🔀 Creando splits...")
        
        indices = np.arange(len(X))
        
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=0.3,
            stratify=y,
            random_state=42
        )
        
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.5,
            stratify=y[temp_idx],
            random_state=42
        )
        
        splits = {'train': train_idx, 'val': val_idx, 'test': test_idx}
        
        # ⭐ GUARDAR SPLITS
        for split_name, indices in splits.items():
            split_path = processed_path / split_name
            split_path.mkdir(exist_ok=True)
            
            print(f"\n💾 Guardando {split_name}: {len(indices)} samples...")
            
            np.save(split_path / 'X.npy', X[indices])
            np.save(split_path / 'y.npy', y[indices])
            
            with open(split_path / 'metadata.json', 'w', encoding='utf-8') as f:
                json.dump([all_meta[i] for i in indices], f, indent=2)
            
            # Mostrar distribución
            unique, counts = np.unique(y[indices], return_counts=True)
            for c_idx, count in zip(unique, counts):
                class_name = class_names[c_idx]
                pct = count / len(indices) * 100
                print(f"      {class_name}: {count} ({pct:.1f}%)")
        
        # Limpiar archivos temporales
        print("\n🧹 Limpiando archivos temporales...")
        import shutil
        shutil.rmtree(temp_path)
        
        print("\n" + "="*60)
        print("✅ DATASET PROCESADO EXITOSAMENTE")
        print("="*60)
        print(f"\nTotal: {len(X)} samples")
        print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
        print(f"\nUbicación: {processed_path.absolute()}\n")

def main():
    """Función principal para ejecutar el preprocesamiento."""
    try:
        preprocessor = VideoPreprocessor()
        preprocessor.process_dataset()
    except Exception as e:
        print(f"\nERROR CRÍTICO: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()