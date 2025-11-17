"""
Script de inferencia para detección de violencia en tiempo real
Optimizado para múltiples cámaras simultáneas
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path
from collections import deque
import time
from threading import Thread, Lock
import queue

# Importar modelo (asegúrate de tener la misma arquitectura)
from train_model import VideoClassifier


class VideoBuffer:
    """Buffer circular para almacenar frames de video"""
    
    def __init__(self, max_frames=16, img_size=(224, 224)):
        self.max_frames = max_frames
        self.img_size = img_size
        self.buffer = deque(maxlen=max_frames)
        self.lock = Lock()
    
    def add_frame(self, frame):
        """Añade un frame al buffer"""
        with self.lock:
            # Resize y normalizar
            frame = cv2.resize(frame, self.img_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0
            self.buffer.append(frame)
    
    def get_sequence(self):
        """Obtiene secuencia de frames para inferencia"""
        with self.lock:
            if len(self.buffer) < self.max_frames:
                # Si no hay suficientes frames, repetir el último
                frames = list(self.buffer)
                while len(frames) < self.max_frames:
                    frames.append(frames[-1] if frames else np.zeros((*self.img_size, 3)))
                return np.array(frames)
            else:
                return np.array(list(self.buffer))
    
    def clear(self):
        """Limpia el buffer"""
        with self.lock:
            self.buffer.clear()
    
    def is_ready(self):
        """Verifica si hay suficientes frames"""
        return len(self.buffer) >= self.max_frames


class ViolenceDetector:
    """Detector de violencia optimizado para tiempo real"""
    
    def __init__(self, model_path, device='cuda', confidence_threshold=0.6):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        
        # Cargar modelo
        self.model = VideoClassifier(num_classes=3)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Labels
        self.labels = {
            0: 'No Violence',
            1: 'Violence',
            2: 'Weaponized'
        }
        
        # Colores para visualización (BGR)
        self.colors = {
            0: (0, 255, 0),    # Verde
            1: (0, 165, 255),  # Naranja
            2: (0, 0, 255)     # Rojo
        }
        
        print(f"✓ Modelo cargado en: {self.device}")
    
    @torch.no_grad()
    def predict(self, frames):
        """
        Realiza predicción sobre secuencia de frames
        Args:
            frames: numpy array de shape [T, H, W, C]
        Returns:
            predicted_class, confidence, all_probabilities
        """
        # Convertir a tensor: [T, H, W, C] -> [1, T, C, H, W]
        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0)
        frames_tensor = frames_tensor.to(self.device)
        
        # Inferencia
        outputs = self.model(frames_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = predicted.item()
        confidence_value = confidence.item()
        all_probs = probabilities[0].cpu().numpy()
        
        return predicted_class, confidence_value, all_probs
    
    def process_frame_sequence(self, frames):
        """
        Procesa secuencia y devuelve resultado con metadata
        """
        start_time = time.time()
        
        predicted_class, confidence, probabilities = self.predict(frames)
        
        inference_time = (time.time() - start_time) * 1000  # ms
        
        result = {
            'class_id': predicted_class,
            'class_name': self.labels[predicted_class],
            'confidence': confidence,
            'probabilities': {
                self.labels[i]: float(prob) for i, prob in enumerate(probabilities)
            },
            'inference_time_ms': inference_time,
            'timestamp': time.time(),
            'alert': predicted_class > 0 and confidence > self.confidence_threshold
        }
        
        return result


class CameraProcessor:
    """Procesa stream de una cámara individual"""
    
    def __init__(self, camera_id, detector, buffer_size=16):
        self.camera_id = camera_id
        self.detector = detector
        self.buffer = VideoBuffer(max_frames=buffer_size)
        self.running = False
        self.thread = None
        self.last_result = None
        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()
    
    def start(self, source):
        """
        Inicia procesamiento de cámara
        Args:
            source: puede ser índice de cámara (0, 1, ...) o URL/path de video
        """
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"No se pudo abrir la cámara: {source}")
        
        self.running = True
        self.thread = Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        
        print(f"✓ Cámara {self.camera_id} iniciada")
    
    def stop(self):
        """Detiene el procesamiento"""
        self.running = False
        if self.thread:
            self.thread.join()
        if hasattr(self, 'cap'):
            self.cap.release()
        print(f"✓ Cámara {self.camera_id} detenida")
    
    def _process_loop(self):
        """Loop principal de procesamiento"""
        while self.running:
            ret, frame = self.cap.read()
            
            if not ret:
                print(f"⚠ Cámara {self.camera_id}: No se pudo leer frame")
                break
            
            # Añadir frame al buffer
            self.buffer.add_frame(frame)
            self.frame_count += 1
            
            # Calcular FPS
            current_time = time.time()
            if current_time - self.last_fps_time >= 1.0:
                self.fps = self.frame_count / (current_time - self.last_fps_time)
                self.frame_count = 0
                self.last_fps_time = current_time
            
            # Realizar inferencia cada N frames (para no sobrecargar)
            if self.buffer.is_ready() and self.frame_count % 8 == 0:
                frames = self.buffer.get_sequence()
                self.last_result = self.detector.process_frame_sequence(frames)
                self.last_result['camera_id'] = self.camera_id
                self.last_result['fps'] = self.fps
    
    def get_last_result(self):
        """Obtiene último resultado de detección"""
        return self.last_result


class MultiCameraSystem:
    """Sistema para gestionar múltiples cámaras simultáneamente"""
    
    def __init__(self, model_path, device='cuda'):
        self.detector = ViolenceDetector(model_path, device)
        self.cameras = {}
        self.alert_callback = None
    
    def add_camera(self, camera_id, source):
        """
        Añade una cámara al sistema
        Args:
            camera_id: identificador único de la cámara
            source: índice o URL del stream
        """
        if camera_id in self.cameras:
            print(f"⚠ Cámara {camera_id} ya existe")
            return
        
        processor = CameraProcessor(camera_id, self.detector)
        try:
            processor.start(source)
            self.cameras[camera_id] = processor
        except Exception as e:
            print(f"✗ Error al añadir cámara {camera_id}: {e}")
    
    def remove_camera(self, camera_id):
        """Elimina una cámara del sistema"""
        if camera_id in self.cameras:
            self.cameras[camera_id].stop()
            del self.cameras[camera_id]
            print(f"✓ Cámara {camera_id} eliminada")
    
    def get_all_results(self):
        """Obtiene resultados de todas las cámaras"""
        results = {}
        for cam_id, processor in self.cameras.items():
            result = processor.get_last_result()
            if result:
                results[cam_id] = result
        return results
    
    def set_alert_callback(self, callback):
        """
        Define función callback para alertas
        Args:
            callback: función que recibe (camera_id, result) cuando hay alerta
        """
        self.alert_callback = callback
    
    def monitor(self, check_interval=1.0):
        """
        Monitorea todas las cámaras y genera alertas
        Args:
            check_interval: intervalo en segundos para chequear
        """
        print("\n🔍 Iniciando monitoreo...")
        print("Presiona Ctrl+C para detener\n")
        
        try:
            while True:
                results = self.get_all_results()
                
                for cam_id, result in results.items():
                    # Mostrar estado
                    status = "🚨 ALERTA" if result['alert'] else "✓ Normal"
                    print(f"[{cam_id}] {status} | {result['class_name']} "
                          f"({result['confidence']:.2%}) | "
                          f"FPS: {result.get('fps', 0):.1f} | "
                          f"Tiempo: {result['inference_time_ms']:.1f}ms")
                    
                    # Callback de alerta
                    if result['alert'] and self.alert_callback:
                        self.alert_callback(cam_id, result)
                
                if results:
                    print("-" * 80)
                
                time.sleep(check_interval)
                
        except KeyboardInterrupt:
            print("\n⏹ Deteniendo monitoreo...")
            self.stop_all()
    
    def stop_all(self):
        """Detiene todas las cámaras"""
        for cam_id in list(self.cameras.keys()):
            self.remove_camera(cam_id)
        print("✓ Sistema detenido")


# ======================== EJEMPLOS DE USO ========================

def example_single_camera():
    """Ejemplo: procesar una sola cámara o video"""
    
    MODEL_PATH = '../models/best_model.pth'
    VIDEO_SOURCE = 0  # 0 para webcam, o path a video
    
    detector = ViolenceDetector(MODEL_PATH)
    buffer = VideoBuffer(max_frames=16)
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    
    print("🎥 Iniciando procesamiento...")
    print("Presiona 'q' para salir\n")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Añadir frame al buffer
        buffer.add_frame(frame)
        
        # Realizar inferencia cuando buffer está listo
        if buffer.is_ready():
            frames = buffer.get_sequence()
            result = detector.process_frame_sequence(frames)
            
            # Dibujar resultado en frame
            label = f"{result['class_name']}: {result['confidence']:.2%}"
            color = detector.colors[result['class_id']]
            
            cv2.putText(frame, label, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            if result['alert']:
                cv2.putText(frame, "ALERT!", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Violence Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def example_multi_camera():
    """Ejemplo: monitorear múltiples cámaras"""
    
    MODEL_PATH = '../models/best_model.pth'
    
    # Callback para alertas
    def on_alert(camera_id, result):
        print(f"\n🚨🚨🚨 ALERTA EN CÁMARA {camera_id} 🚨🚨🚨")
        print(f"Detección: {result['class_name']}")
        print(f"Confianza: {result['confidence']:.2%}")
        print(f"Timestamp: {time.ctime(result['timestamp'])}\n")
        # Aquí puedes agregar: enviar notificación, guardar video, etc.
    
    # Crear sistema
    system = MultiCameraSystem(MODEL_PATH)
    system.set_alert_callback(on_alert)
    
    # Añadir cámaras (ajusta según tus fuentes)
    system.add_camera('Camera_1', 0)  # Webcam
    # system.add_camera('Camera_2', 'rtsp://192.168.1.100:554/stream')
    # system.add_camera('Camera_3', 'path/to/video.mp4')
    
    # Monitorear
    system.monitor(check_interval=0.5)


def example_batch_inference():
    """Ejemplo: inferencia en lote de videos"""
    
    MODEL_PATH = '../models/best_model.pth'
    VIDEO_DIR = Path('videos_to_analyze')
    
    detector = ViolenceDetector(MODEL_PATH)
    
    results_all = []
    
    for video_path in VIDEO_DIR.glob('*.mp4'):
        print(f"\nProcesando: {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        buffer = VideoBuffer(max_frames=16)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            buffer.add_frame(frame)
        
        cap.release()
        
        if buffer.is_ready():
            frames = buffer.get_sequence()
            result = detector.process_frame_sequence(frames)
            result['video_file'] = video_path.name
            results_all.append(result)
            
            print(f"  Resultado: {result['class_name']} ({result['confidence']:.2%})")
    
    # Guardar resultados
    import json
    with open('batch_results.json', 'w') as f:
        json.dump(results_all, f, indent=2)
    
    print(f"\n✓ Resultados guardados en: batch_results.json")


# ======================== MAIN ========================

if __name__ == "__main__":
    import sys
    
    # Si no hay argumentos, mostrar ayuda
    if len(sys.argv) < 2:
        print("\n" + "="*60)
        print("SISTEMA DE DETECCIÓN DE VIOLENCIA - INFERENCIA")
        print("="*60)
        print("\nModos disponibles:")
        print("  python inference.py single     - Procesar una cámara/webcam")
        print("  python inference.py multi      - Monitorear múltiples cámaras")
        print("  python inference.py batch      - Inferencia en lote de videos")
        print("\nEjemplos:")
        print("  python inference.py single")
        print("  python inference.py multi")
        print("  python inference.py batch")
        print("\n" + "="*60 + "\n")
        sys.exit(1)
    
    mode = sys.argv[1].lower()
    
    try:
        if mode == 'single':
            example_single_camera()
        elif mode == 'multi':
            example_multi_camera()
        elif mode == 'batch':
            example_batch_inference()
        else:
            print(f"❌ Modo desconocido: {mode}")
            print("Modos válidos: single, multi, batch")
    except KeyboardInterrupt:
        print("\n\n⏹  Programa interrumpido por el usuario")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()