# test_batch.py
from pathlib import Path
from test_model import test_video
import pandas as pd

results = []

# Probar 5 videos de cada clase
for class_folder in ['0_normal', '1_violence', '2_weaponized']:
    folder = Path(f'data/raw/{class_folder}')
    videos = list(folder.glob('*.mp4'))[:5]  # Primeros 5
    
    for video in videos:
        print(f"\nProbando: {video.name}")
        result = test_video(str(video))
        results.append({
            'video': video.name,
            'true_class': class_folder,
            'predicted_class': result['class'],
            'confidence': result['confidence'],
            'is_alert': result['is_alert']
        })

# Guardar resultados
df = pd.DataFrame(results)
df.to_csv('test_results.csv', index=False)

print("\n" + "="*60)
print("RESUMEN")
print("="*60)
print(df)
print(f"\nResultados guardados en: test_results.csv")
