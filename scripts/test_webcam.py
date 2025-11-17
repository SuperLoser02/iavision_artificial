import torch
import cv2
import numpy as np
from pathlib import Path
import sys

# Importar el modelo
from train_model import VideoClassifier

print("\n" + "="*60)
print("DETECCIÓN DE VIOLENCIA EN TIEMPO REAL")
print("="*60 + "\n")

# 1. Verificar GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Dispositivo: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# 2. Cargar modelo (ruta corregida)
print("\n📦 Cargando modelo...")
MODEL_PATH = Path(__file__).parent.parent / 'models' / 'best_model.pth'

if not MODEL_PATH.exists():
    print(f"❌ Error: Modelo no encontrado en {MODEL_PATH}")
    print("\nVerifica que el archivo exista:")
    print(f"   {MODEL_PATH}")
    sys.exit(1)

model = VideoClassifier(num_classes=3)
checkpoint = torch.load(str(MODEL_PATH), map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()
print(f"✓ Modelo cargado desde: {MODEL_PATH}")

# 3. Configuración
class_names = {0: 'No Violence', 1: 'Violence', 2: 'Weaponized'}
colors = {
    0: (0, 255, 0),    # Verde
    1: (0, 165, 255),  # Naranja  
    2: (0, 0, 255)     # Rojo
}

buffer = []
max_frames = 16
confidence_threshold = 0.6

# 4. Función de predicción
@torch.no_grad()
def predict(frames):
    """Predice sobre secuencia de frames"""
    frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0)
    frames_tensor = frames_tensor.to(device)
    
    outputs = model(frames_tensor)
    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)
    
    return predicted.item(), confidence.item(), probabilities[0].cpu().numpy()

# 5. Abrir cámara/video
print("\n📹 Configuración de video:")
print("   Opciones:")
print("   1. Presiona ENTER para usar webcam")
print("   2. O ingresa ruta de video (ej: ../data/raw/1_violence/video.mp4)")

video_input = input("\n   Selección: ").strip()

if video_input == "" or video_input == "1":
    VIDEO_SOURCE = 0
    print("   ✓ Usando webcam")
else:
    VIDEO_SOURCE = video_input
    print(f"   ✓ Usando video: {VIDEO_SOURCE}")

print("\n🎮 Controles:")
print("   - Presiona 'q' para salir")
print("   - Presiona 'r' para resetear buffer")
print("   - Presiona 's' para captura de pantalla")
print()

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    print("❌ No se pudo abrir la cámara/video")
    print("\n   Soluciones:")
    print("   - Si es webcam: prueba cambiar a índice 1 o 2")
    print("   - Si es video: verifica la ruta completa")
    sys.exit(1)

# Obtener info del video
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"\n✓ Video abierto:")
print(f"   Resolución: {width}x{height}")
print(f"   FPS: {fps:.1f}")
print("\n🔍 Iniciando detección...\n")

frame_count = 0
last_prediction = None

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("\n⚠️  Fin del video o error leyendo frame")
        break
    
    frame_count += 1
    
    # Procesar frame
    frame_resized = cv2.resize(frame, (224, 224))
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_normalized = frame_rgb.astype(np.float32) / 255.0
    
    # Añadir al buffer
    buffer.append(frame_normalized)
    if len(buffer) > max_frames:
        buffer.pop(0)
    
    # Realizar predicción cada 8 frames
    if len(buffer) >= max_frames and frame_count % 8 == 0:
        frames_array = np.array(buffer)
        predicted_class, confidence, probs = predict(frames_array)
        
        last_prediction = {
            'class': predicted_class,
            'confidence': confidence,
            'probs': probs,
            'is_alert': predicted_class > 0 and confidence > confidence_threshold
        }
    
    # Dibujar información
    if last_prediction:
        # Fondo semi-transparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (500, 160), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Clase predicha
        label = f"{class_names[last_prediction['class']]}"
        conf_text = f"{last_prediction['confidence']:.1%}"
        color = colors[last_prediction['class']]
        
        cv2.putText(frame, label, (20, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
        cv2.putText(frame, conf_text, (20, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        # Probabilidades
        y = 120
        for i, prob in enumerate(last_prediction['probs']):
            bar_width = int(prob * 200)
            cv2.rectangle(frame, (20, y), (20 + bar_width, y + 15), colors[i], -1)
            text = f"{class_names[i][:10]}: {prob:.1%}"
            cv2.putText(frame, text, (230, y + 12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20
        
        # Alerta
        if last_prediction['is_alert']:
            alert_text = "ALERTA!" if last_prediction['class'] == 2 else "ADVERTENCIA"
            cv2.putText(frame, alert_text, (20, height - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 5)
    else:
        # Mostrar estado del buffer
        status = f"Cargando buffer: {len(buffer)}/{max_frames}"
        cv2.putText(frame, status, (20, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # Info adicional
    cv2.putText(frame, f"Frame: {frame_count}", (width - 180, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Mostrar
    cv2.imshow('Deteccion de Violencia - Presiona Q para salir', frame)
    
    # Controles
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\n👋 Saliendo...")
        break
    elif key == ord('r'):
        buffer.clear()
        last_prediction = None
        print("🔄 Buffer reseteado")
    elif key == ord('s'):
        screenshot_path = f'screenshot_{frame_count}.jpg'
        cv2.imwrite(screenshot_path, frame)
        print(f"📸 Captura guardada: {screenshot_path}")

cap.release()
cv2.destroyAllWindows()

print("\n✅ Programa terminado")
print(f"   Total de frames procesados: {frame_count}")