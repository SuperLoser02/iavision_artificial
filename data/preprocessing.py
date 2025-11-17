"""
Script para preparar datos de videos e imágenes para entrenamiento
Extrae frames, normaliza y crea datasets balanceados
"""

import cv2
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from sklearn.model_selection import train_test_split

class DataPreparator:
    def __init__(self, raw_data_path, output_path, frames_per_video=16, img_size=(224, 224)):
        self.raw_data_path = Path(raw_data_path)
        self.output_path = Path(output_path)
        self.frames_per_video = frames_per_video
        self.img_size = img_size
        
        # Crear estructura de directorios
        self.setup_directories()
        
        # Mapeo de clases
        self.class_mapping = {
            '0_normal': 0,
            '1_violence': 1,
            '2_weaponized': 2
        }
        
    def setup_directories(self):
        """Crea estructura de directorios para datos procesados"""
        for split in ['train', 'val', 'test']:
            for class_id in range(3):
                path = self.output_path / split / str(class_id)
                path.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Estructura de directorios creada en: {self.output_path}")
    
    def extract_frames_from_video(self, video_path):
        """Extrae frames uniformemente distribuidos de un video"""
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"⚠ No se pudo abrir: {video_path}")
            return None
        
        # Obtener información del video
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < 1:
            cap.release()
            return None
        
        # Calcular índices de frames a extraer (uniformemente distribuidos)
        if total_frames < self.frames_per_video:
            # Si el video tiene menos frames, repetir el último
            indices = list(range(total_frames)) + [total_frames-1] * (self.frames_per_video - total_frames)
        else:
            indices = np.linspace(0, total_frames-1, self.frames_per_video, dtype=int)
        
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                # Resize y convertir a RGB
                frame = cv2.resize(frame, self.img_size)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                # Si falla, usar el último frame válido
                if frames:
                    frames.append(frames[-1])
        
        cap.release()
        
        if len(frames) == self.frames_per_video:
            return np.array(frames)
        else:
            return None
    
    def process_image_as_video(self, img_path):
        """Convierte una imagen en secuencia de frames (para weaponized)"""
        img = cv2.imread(str(img_path))
        
        if img is None:
            print(f"⚠ No se pudo abrir: {img_path}")
            return None
        
        # Resize y convertir a RGB
        img = cv2.resize(img, self.img_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Repetir la imagen para crear secuencia
        frames = np.array([img] * self.frames_per_video)
        
        return frames
    
    def process_class_folder(self, class_folder_name):
        """Procesa todos los archivos de una clase"""
        class_path = self.raw_data_path / class_folder_name
        class_id = self.class_mapping[class_folder_name]
        
        print(f"\n📁 Procesando clase: {class_folder_name} (ID: {class_id})")
        
        processed_data = []
        
        # Obtener todos los archivos
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        files = list(class_path.iterdir())
        
        for file_path in tqdm(files, desc=f"Procesando {class_folder_name}"):
            frames = None
            
            # Procesar según el tipo de archivo
            if file_path.suffix.lower() in video_extensions:
                frames = self.extract_frames_from_video(file_path)
            elif file_path.suffix.lower() in image_extensions:
                frames = self.process_image_as_video(file_path)
            
            if frames is not None:
                processed_data.append({
                    'frames': frames,
                    'label': class_id,
                    'original_file': str(file_path.name)
                })
        
        print(f"✓ Procesados: {len(processed_data)} archivos")
        return processed_data
    
    def save_processed_sample(self, frames, label, split, sample_idx):
        """Guarda un sample procesado como archivo .npy"""
        output_file = self.output_path / split / str(label) / f"sample_{sample_idx:06d}.npy"
        np.save(output_file, frames)
        return str(output_file)
    
    def create_dataset_splits(self, all_data, test_size=0.15, val_size=0.15):
        """Divide los datos en train/val/test manteniendo balance"""
        
        # Agrupar por clase
        data_by_class = {0: [], 1: [], 2: []}
        for sample in all_data:
            data_by_class[sample['label']].append(sample)
        
        train_data, val_data, test_data = [], [], []
        
        # Dividir cada clase independientemente
        for class_id, samples in data_by_class.items():
            print(f"\nClase {class_id}: {len(samples)} samples")
            
            # Primer split: train vs (val+test)
            train, temp = train_test_split(
                samples, 
                test_size=(test_size + val_size), 
                random_state=42
            )
            
            # Segundo split: val vs test
            val_ratio = val_size / (test_size + val_size)
            val, test = train_test_split(
                temp,
                test_size=(1 - val_ratio),
                random_state=42
            )
            
            train_data.extend(train)
            val_data.extend(val)
            test_data.extend(test)
            
            print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
        
        return train_data, val_data, test_data
    
    def save_dataset_info(self, train_data, val_data, test_data):
        """Guarda información del dataset"""
        info = {
            'frames_per_video': self.frames_per_video,
            'image_size': self.img_size,
            'class_mapping': {v: k for k, v in self.class_mapping.items()},
            'splits': {
                'train': len(train_data),
                'val': len(val_data),
                'test': len(test_data)
            },
            'class_distribution': {
                'train': {i: sum(1 for x in train_data if x['label'] == i) for i in range(3)},
                'val': {i: sum(1 for x in val_data if x['label'] == i) for i in range(3)},
                'test': {i: sum(1 for x in test_data if x['label'] == i) for i in range(3)}
            }
        }
        
        info_path = self.output_path / 'dataset_info.json'
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=4)
        
        print(f"\n✓ Información del dataset guardada en: {info_path}")
        return info
    
    def run(self):
        """Ejecuta todo el pipeline de preparación"""
        print("="*60)
        print("PREPARACIÓN DE DATOS PARA DETECCIÓN DE VIOLENCIA")
        print("="*60)
        
        all_processed_data = []
        
        # Procesar cada clase
        for class_folder in self.class_mapping.keys():
            class_data = self.process_class_folder(class_folder)
            all_processed_data.extend(class_data)
        
        print(f"\n📊 Total de samples procesados: {len(all_processed_data)}")
        
        # Crear splits
        print("\n" + "="*60)
        print("DIVIDIENDO DATOS EN TRAIN/VAL/TEST")
        print("="*60)
        
        train_data, val_data, test_data = self.create_dataset_splits(all_processed_data)
        
        # Guardar samples
        print("\n" + "="*60)
        print("GUARDANDO SAMPLES PROCESADOS")
        print("="*60)
        
        splits = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }
        
        for split_name, split_data in splits.items():
            print(f"\nGuardando {split_name}...")
            for idx, sample in enumerate(tqdm(split_data)):
                self.save_processed_sample(
                    sample['frames'],
                    sample['label'],
                    split_name,
                    idx
                )
        
        # Guardar información
        info = self.save_dataset_info(train_data, val_data, test_data)
        
        print("\n" + "="*60)
        print("✅ PREPARACIÓN COMPLETADA")
        print("="*60)
        print(f"\nResumen:")
        print(f"  • Train: {info['splits']['train']} samples")
        print(f"  • Val: {info['splits']['val']} samples")
        print(f"  • Test: {info['splits']['test']} samples")
        print(f"\nDistribución por clase (Train):")
        for class_id, count in info['class_distribution']['train'].items():
            print(f"  • Clase {class_id}: {count} samples")
        

if __name__ == "__main__":
    # Configuración
    RAW_DATA_PATH = "data/raw"
    OUTPUT_PATH = "data/processed"
    
    # Crear preparador y ejecutar
    preparator = DataPreparator(
        raw_data_path=RAW_DATA_PATH,
        output_path=OUTPUT_PATH,
        frames_per_video=16,
        img_size=(224, 224)
    )
    
    preparator.run()
    
    print("\n🎉 ¡Datos listos para entrenamiento!")
    print(f"📂 Los datos procesados están en: {OUTPUT_PATH}")