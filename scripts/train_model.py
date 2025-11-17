"""
Script de entrenamiento para modelo de detección de violencia
Arquitectura: MobileNetV3 + LSTM con Focal Loss
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_small
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ======================== DATASET ========================

class ViolenceDataset(Dataset):
    def __init__(self, data_path, split='train', transform=None):
        self.data_path = Path(data_path) / split
        self.transform = transform
        self.samples = []
        
        # Cargar todos los samples
        for class_id in range(3):
            class_path = self.data_path / str(class_id)
            if class_path.exists():
                for sample_file in class_path.glob('*.npy'):
                    self.samples.append({
                        'path': sample_file,
                        'label': class_id
                    })
        
        print(f"✓ Cargados {len(self.samples)} samples del split '{split}'")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Cargar frames (shape: [16, 224, 224, 3])
        frames = np.load(sample['path'])
        
        # Normalizar a [0, 1]
        frames = frames.astype(np.float32) / 255.0
        
        # Aplicar transformaciones si existen
        if self.transform:
            frames = self.transform(frames)
        
        # Convertir a tensor y reordenar dimensiones: [T, H, W, C] -> [T, C, H, W]
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        
        label = torch.tensor(sample['label'], dtype=torch.long)
        
        return frames, label


class AugmentedViolenceDataset(ViolenceDataset):
    """Dataset con data augmentation para training"""
    
    def __getitem__(self, idx):
        frames, label = super().__getitem__(idx)
        
        # Data augmentation
        # Horizontal flip aleatorio
        if torch.rand(1) > 0.5:
            frames = torch.flip(frames, [3])
        
        # Brightness y contrast
        if torch.rand(1) > 0.5:
            brightness_factor = 0.8 + torch.rand(1) * 0.4  # [0.8, 1.2]
            frames = frames * brightness_factor
            frames = torch.clamp(frames, 0, 1)
        
        # Augmentation extra para clase weaponized (clase 2)
        if label == 2 and torch.rand(1) > 0.5:
            # Rotación pequeña simulada con crop aleatorio
            crop_size = int(224 * 0.9)
            top = torch.randint(0, 224 - crop_size, (1,)).item()
            left = torch.randint(0, 224 - crop_size, (1,)).item()
            frames = frames[:, :, top:top+crop_size, left:left+crop_size]
            frames = torch.nn.functional.interpolate(
                frames.permute(1, 0, 2, 3),
                size=(224, 224),
                mode='bilinear'
            ).permute(1, 0, 2, 3)
        
        return frames, label


# ======================== MODEL ========================

class VideoClassifier(nn.Module):
    def __init__(self, num_classes=3, hidden_size=256, num_lstm_layers=2):
        super(VideoClassifier, self).__init__()
        
        # Feature extractor: MobileNetV3 (sin la capa clasificadora)
        mobilenet = mobilenet_v3_small(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(mobilenet.children())[:-1])
        
        # Congelar primeras capas (fine-tuning)
        for param in list(self.feature_extractor.parameters())[:-20]:
            param.requires_grad = False
        
        # MobileNetV3 small output: 576 features
        feature_size = 576
        
        # LSTM para secuencia temporal
        self.lstm = nn.LSTM(
            input_size=feature_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )
        
        # Clasificador
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),  # *2 por bidirectional
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # x shape: [batch, time, channels, height, width]
        batch_size, time_steps, c, h, w = x.size()
        
        # Extraer features de cada frame
        features = []
        for t in range(time_steps):
            frame = x[:, t, :, :, :]
            feat = self.feature_extractor(frame)
            feat = feat.view(batch_size, -1)
            features.append(feat)
        
        # Stack temporal: [batch, time, features]
        features = torch.stack(features, dim=1)
        
        # LSTM
        lstm_out, _ = self.lstm(features)
        
        # Usar último output del LSTM
        last_output = lstm_out[:, -1, :]
        
        # Clasificación
        output = self.classifier(last_output)
        
        return output


# ======================== FOCAL LOSS ========================

class FocalLoss(nn.Module):
    """Focal Loss para manejar desbalance de clases"""
    
    def __init__(self, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Pesos por clase
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss


# ======================== TRAINER ========================

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, class_weights=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss con pesos de clase
        if class_weights is not None:
            class_weights = torch.FloatTensor(class_weights).to(device)
        self.criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        
        # Optimizer con learning rate diferenciado
        self.optimizer = optim.AdamW([
            {'params': self.model.feature_extractor.parameters(), 'lr': 1e-5},
            {'params': self.model.lstm.parameters(), 'lr': 1e-4},
            {'params': self.model.classifier.parameters(), 'lr': 1e-4}
        ], weight_decay=1e-4)
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5
        )
        
        # Historia
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
    
    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for frames, labels in pbar:
            frames, labels = frames.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(frames)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100*correct/total:.2f}%"})
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for frames, labels in tqdm(self.val_loader, desc="Validation"):
                frames, labels = frames.to(self.device), labels.to(self.device)
                
                outputs = self.model(frames)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc, all_preds, all_labels
    
    def train(self, epochs, save_path='models'):
        save_path = Path(save_path)
        save_path.mkdir(exist_ok=True)
        
        best_val_acc = 0.0
        
        print("\n" + "="*60)
        print("INICIANDO ENTRENAMIENTO")
        print("="*60)
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 40)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_preds, val_labels = self.validate()
            
            # Scheduler
            self.scheduler.step(val_loss)
            
            # Guardar historia
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"\nResultados:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Guardar mejor modelo
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss
                }, save_path / 'best_model.pth')
                print(f"  ✓ Mejor modelo guardado (Val Acc: {val_acc:.2f}%)")
        
        # Guardar modelo final
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': self.history
        }, save_path / 'final_model.pth')
        
        print("\n" + "="*60)
        print("✅ ENTRENAMIENTO COMPLETADO")
        print("="*60)
        print(f"Mejor Val Accuracy: {best_val_acc:.2f}%")
        
        return self.history
    
    def plot_history(self, save_path='models'):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(self.history['train_loss'], label='Train Loss')
        ax1.plot(self.history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy
        ax2.plot(self.history['train_acc'], label='Train Acc')
        ax2.plot(self.history['val_acc'], label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(Path(save_path) / 'training_history.png', dpi=300, bbox_inches='tight')
        print(f"✓ Gráfico guardado en: {save_path}/training_history.png")
        plt.close()


# ======================== EVALUATOR ========================

class Evaluator:
    def __init__(self, model, test_loader, device):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
    
    def evaluate(self):
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for frames, labels in tqdm(self.test_loader, desc="Evaluating"):
                frames = frames.to(self.device)
                outputs = self.model(frames)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # Métricas
        class_names = ['No Violence', 'Violence', 'Weaponized']
        
        print("\n" + "="*60)
        print("RESULTADOS EN TEST SET")
        print("="*60)
        
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names))
        
        # Matriz de confusión
        cm = confusion_matrix(all_labels, all_preds)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Matriz de confusión guardada en: models/confusion_matrix.png")
        plt.close()
        
        return all_preds, all_labels


# ======================== MAIN ========================

def calculate_class_weights(data_path):
    """Calcula pesos de clase basado en frecuencia inversa"""
    class_counts = []
    for class_id in range(3):
        class_path = Path(data_path) / 'train' / str(class_id)
        count = len(list(class_path.glob('*.npy')))
        class_counts.append(count)
    
    total = sum(class_counts)
    weights = [total / (3 * count) for count in class_counts]
    
    print(f"\nPesos de clase calculados:")
    for i, (count, weight) in enumerate(zip(class_counts, weights)):
        print(f"  Clase {i}: {count} samples → peso: {weight:.3f}")
    
    return weights


def main():
    # Configuración
    DATA_PATH = 'data/processed'
    BATCH_SIZE = 8  # Ajustado para RTX 2600
    EPOCHS = 30
    NUM_WORKERS = 4
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Dispositivo: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memoria disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Calcular pesos de clase
    class_weights = calculate_class_weights(DATA_PATH)
    
    # Datasets
    print("\n📂 Cargando datasets...")
    train_dataset = AugmentedViolenceDataset(DATA_PATH, split='train')
    val_dataset = ViolenceDataset(DATA_PATH, split='val')
    test_dataset = ViolenceDataset(DATA_PATH, split='test')
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, 
                            shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    # Modelo
    print("\n🤖 Creando modelo...")
    model = VideoClassifier(num_classes=3, hidden_size=256, num_lstm_layers=2)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parámetros totales: {total_params:,}")
    print(f"  Parámetros entrenables: {trainable_params:,}")
    
    # Entrenamiento
    trainer = Trainer(model, train_loader, val_loader, device, class_weights)
    history = trainer.train(epochs=EPOCHS)
    trainer.plot_history()
    
    # Evaluación en test
    print("\n📊 Evaluando en test set...")
    checkpoint = torch.load('models/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    evaluator = Evaluator(model, test_loader, device)
    evaluator.evaluate()
    
    print("\n🎉 ¡Proceso completado exitosamente!")
    print("📁 Archivos generados:")
    print("  • models/best_model.pth - Mejor modelo")
    print("  • models/final_model.pth - Modelo final")
    print("  • models/training_history.png - Gráficos de entrenamiento")
    print("  • models/confusion_matrix.png - Matriz de confusión")


if __name__ == "__main__":
    main()