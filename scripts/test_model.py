import torch
import cv2
import numpy as np
from pathlib import Path
import sys

# Importar modelo
sys.path.append('scripts')
from train_model import VideoClassifier

def test_video(video_path, model_path='models/best_model.pth'):
    """Prueba el modelo con un video"""
    
    print(f"\n{'='*60}")
    print(f"PROBANDO MODELO CON VIDEO")
    print(f"{'='*60}\n")
    
    # Cargar modelo
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Dispositivo: {device}")
    
    model = VideoClassifier(num_classes=3)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("✓ Modelo cargado\n")
    
    # Abrir video
    print(f"📹 Video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ No se pudo abrir el video")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"   FPS: {fps:.1f}")
    print(f"   Duración: {duration:.1f}s")
    print(f"   Frames totales: {total_frames}\n")
    
    # Extraer 16 frames uniformemente
    print("🔄 Extrayendo 16 frames...")
    frames = []
    indices = np.linspace(0, total_frames-1, 16, dtype=int) if total_frames >= 16 else list(range(total_frames))
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
    
    cap.release()
    
    # Rellenar si faltan frames
    while len(frames) < 16:
        frames.append(frames[-1])
    
    frames_array = np.array(frames)
    print(f"✓ {len(frames)} frames extraídos\n")
    
    # Predicción
    print("🤖 Realizando predicción...")
    frames_tensor = torch.from_numpy(frames_array).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    
    import time
    start = time.time()
    
    with torch.no_grad():
        outputs = model(frames_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    inference_time = (time.time() - start) * 1000
    
    # Resultados
    class_names = {0: 'No Violence', 1: 'Violence', 2: 'Weaponized'}
    predicted_class = predicted.item()
    confidence_value = confidence.item()
    all_probs = probabilities[0].cpu().numpy()
    
    print(f"\n{'='*60}")
    print(f"RESULTADOS")
    print(f"{'='*60}\n")
    
    print(f"🎯 Predicción: {class_names[predicted_class]}")
    print(f"📊 Confianza: {confidence_value:.2%}")
    print(f"⏱️  Tiempo: {inference_time:.1f}ms\n")
    
    print("Probabilidades por clase:")
    for i, prob in enumerate(all_probs):
        bar = '█' * int(prob * 50)
        print(f"  {class_names[i]:15s} {prob:.2%} {bar}")
    
    # ¿Es alerta?
    is_alert = predicted_class > 0 and confidence_value > 0.6
    
    print(f"\n{'='*60}")
    if is_alert:
        icon = "🚨" if predicted_class == 2 else "⚠️"
        print(f"{icon} ALERTA: Se detectó {class_names[predicted_class]}")
    else:
        print("✅ NO HAY ALERTA: Todo normal")
    print(f"{'='*60}\n")
    
    return {
        'class': class_names[predicted_class],
        'confidence': confidence_value,
        'is_alert': is_alert,
        'inference_time_ms': inference_time
    }


if __name__ == "__main__":
    # Probar con diferentes videos
    test_videos = [
        "data/raw/0_normal",      # Videos normales
        "data/raw/1_violence",    # Videos con violencia
        "data/raw/2_weaponized",  # Videos con armas
    ]
    
    print("\n" + "="*60)
    print("PRUEBA DEL MODELO ENTRENADO")
    print("="*60)
    
    # Encontrar un video de cada clase
    for folder_path in test_videos:
        folder = Path(folder_path)
        if not folder.exists():
            continue
        
        # Buscar primer video
        video_file = None
        for ext in ['.mp4', '.avi']:
            videos = list(folder.glob(f'*{ext}'))
            if videos:
                video_file = videos[0]
                break
        
        if video_file:
            print(f"\n{'='*60}")
            print(f"PROBANDO: {folder.name}")
            print(f"{'='*60}")
            test_video(str(video_file))
            
            input("\nPresiona Enter para continuar con el siguiente video...")
            