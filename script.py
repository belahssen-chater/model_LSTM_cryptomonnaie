import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("Starting LSTM ETHUSDT - Improved Visualization...")

# ================================================================================================
# 1. CHARGEMENT DES DONNÉES
# ================================================================================================

def load_data_simple(filepath):
    """Chargement des données avec timestamps préservés"""
    print("Loading JSON data...")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    records = []
    
    for hit in data['hits']['hits']:
        source = hit['_source']
        
        # Filtrer pour ETHUSDT seulement
        if source.get('symbol') != 'ETHUSDT':
        #if source.get('symbol') != 'BTCUSDT':
        #if source.get('symbol') != 'BNBUSDT':
        #if source.get('symbol') != 'SOLUSDT':
            continue
            
        price = source.get('price')
        quantity = source.get('quantity')
        timestamp = source.get('timestamp')
        
        if price is not None and quantity is not None and timestamp is not None:
            records.append({
                'timestamp': timestamp,
                'price': float(price),
                'quantity': float(quantity),
                'spread': float(source.get('spread', 0.01))
            })
    
    print(f"Loaded {len(records)} ETHUSDT records")
    
    # Créer DataFrame avec index temporel
    df = pd.DataFrame(records)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Price range: {df['price'].min():.2f} - {df['price'].max():.2f} USDT")
    print(f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Data points: {len(df)}")
    
    return df

def create_features_with_time(df):
    """Création des features en gardant les timestamps"""
    print("Creating features...")
    
    df = df.copy()
    
    # Features techniques simples
    df['price_change'] = df['price'].pct_change()
    df['log_return'] = np.log(df['price'] / df['price'].shift(1))
    df['ma_5'] = df['price'].rolling(5, min_periods=1).mean()
    df['ma_10'] = df['price'].rolling(10, min_periods=1).mean()
    df['volume_ma'] = df['quantity'].rolling(5, min_periods=1).mean()
    df['volume_ratio'] = df['quantity'] / df['volume_ma']
    df['price_vs_ma5'] = (df['price'] - df['ma_5']) / df['ma_5']
    df['volatility'] = df['log_return'].rolling(10, min_periods=1).std()
    df['momentum'] = df['log_return'].rolling(5, min_periods=1).sum()
    
    # Nettoyer
    df = df.fillna(method='ffill').fillna(0)
    df = df.replace([np.inf, -np.inf], 0)
    
    print(f"Features created. Shape: {df.shape}")
    
    return df

# ================================================================================================
# 2. PRÉPARATION DONNÉES AVEC TIMESTAMPS
# ================================================================================================

def create_sequences_with_timestamps(df, seq_length=20):
    """Créer séquences en gardant les timestamps pour le plotting"""
    print(f"Creating sequences with timestamps (length={seq_length})...")
    
    # Features pour le modèle
    feature_cols = ['price', 'quantity', 'price_change', 'price_vs_ma5', 
                   'volume_ratio', 'volatility', 'momentum']
    
    # Vérifier les colonnes disponibles
    available_cols = [col for col in feature_cols if col in df.columns]
    print(f"Using features: {available_cols}")
    
    # Préparer les données
    features = df[available_cols].values
    prices = df['price'].values
    timestamps = df['timestamp'].values
    
    # Normalisation séparée
    feature_scaler = MinMaxScaler()
    price_scaler = MinMaxScaler()
    
    features_scaled = feature_scaler.fit_transform(features)
    prices_scaled = price_scaler.fit_transform(prices.reshape(-1, 1)).flatten()
    
    # Créer les séquences
    X, y, timestamps_seq = [], [], []
    
    for i in range(seq_length, len(features_scaled)):
        X.append(features_scaled[i-seq_length:i])
        y.append(prices_scaled[i])
        timestamps_seq.append(timestamps[i])  # Timestamp pour ce point
    
    X = np.array(X)
    y = np.array(y)
    timestamps_seq = np.array(timestamps_seq)
    
    print(f"Created {len(X)} sequences with timestamps")
    
    return X, y, timestamps_seq, feature_scaler, price_scaler, available_cols

# ================================================================================================
# 3. MODÈLE LSTM
# ================================================================================================

class PriceLSTM(nn.Module):
    """LSTM optimisé pour prédiction de prix"""
    
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(PriceLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size // 2, 1)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out

# ================================================================================================
# 4. ENTRAÎNEMENT
# ================================================================================================

def train_model(model, X_train, y_train, X_val, y_val, epochs=50):
    """Entraînement du modèle"""
    print("Training model...")
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.7)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        
        train_pred = model(X_train).squeeze()
        train_loss = criterion(train_pred, y_train)
        
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val).squeeze()
            val_loss = criterion(val_pred, y_val)
        
        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())
        scheduler.step()
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model_temp.pt')
        else:
            patience_counter += 1
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    model.load_state_dict(torch.load('best_model_temp.pt'))
    print("Training completed")
    
    return train_losses, val_losses

# ================================================================================================
# 5. VISUALISATION AMÉLIORÉE
# ================================================================================================

def plot_improved_price_history(df, timestamps_train, timestamps_val, timestamps_test, 
                               y_train_real, y_val_real, y_test_real, predictions_real):
    """Graphique amélioré avec séparation claire des phases"""
    print("Creating improved price history plot...")
    
    plt.figure(figsize=(16, 10))
    
    # Convertir les timestamps
    timestamps_train = pd.to_datetime(timestamps_train)
    timestamps_val = pd.to_datetime(timestamps_val) 
    timestamps_test = pd.to_datetime(timestamps_test)
    
    # 1. Phase d'entraînement (gris foncé)
    plt.plot(timestamps_train, y_train_real, color='darkgray', alpha=0.7, linewidth=1.5, 
             label='Training Data', zorder=1)
    
    # 2. Phase de validation (orange)
    plt.plot(timestamps_val, y_val_real, color='orange', alpha=0.8, linewidth=1.8, 
             label='Validation Data', zorder=2)
    
    # 3. Phase de test - prix réels (bleu épais)
    plt.plot(timestamps_test, y_test_real, color='blue', linewidth=2.5, 
             label='Actual Prices (Test)', alpha=0.9, zorder=4)
    
    # 4. Prédictions LSTM (rouge épais avec marqueurs)
    plt.plot(timestamps_test, predictions_real, color='red', linewidth=2.5, 
             label='LSTM Predictions', alpha=0.9, zorder=5, linestyle='-', marker='o', markersize=2)
    
    # Ajouter des lignes verticales pour séparer les phases
    if len(timestamps_val) > 0:
        plt.axvline(x=timestamps_val[0], color='green', linestyle='--', alpha=0.6, linewidth=1.5)
        plt.text(timestamps_val[0], plt.ylim()[1]*0.95, 'Validation Start', 
                rotation=90, ha='right', va='top', color='green', fontsize=10)
    
    if len(timestamps_test) > 0:
        plt.axvline(x=timestamps_test[0], color='purple', linestyle='--', alpha=0.6, linewidth=1.5)
        plt.text(timestamps_test[0], plt.ylim()[1]*0.95, 'Test Start', 
                rotation=90, ha='right', va='top', color='purple', fontsize=10)
    
    # Calculer et afficher les métriques
    rmse = np.sqrt(np.mean((y_test_real - predictions_real)**2))
    mae = np.mean(np.abs(y_test_real - predictions_real))
    mape = np.mean(np.abs((y_test_real - predictions_real) / y_test_real)) * 100
    
    # Configuration du graphique
    plt.title('ETHUSDT Price Prediction - Complete Training History + LSTM Forecast', 
              fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Time', fontsize=14, fontweight='bold')
    plt.ylabel('Price (USDT)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=12, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Ajouter boîte d'informations
    info_text = f'''Model Performance:
RMSE: {rmse:.4f} USDT
MAE: {mae:.4f} USDT
MAPE: {mape:.2f}%

Data Splits:
Train: {len(y_train_real)} points
Val: {len(y_val_real)} points  
Test: {len(y_test_real)} points'''
    
    props = dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8, edgecolor='navy')
    plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props, family='monospace')
    
    # Améliorer l'affichage des dates
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Sauvegarder
    plt.savefig('ethusdt_improved_history.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()
    
    print("Improved history plot saved as 'ethusdt_improved_history.png'")

def plot_focused_prediction_window(timestamps_test, y_test_real, predictions_real):
    """Graphique focalisé uniquement sur la fenêtre de prédiction"""
    print("Creating focused prediction window...")
    
    plt.figure(figsize=(14, 8))
    
    timestamps_test = pd.to_datetime(timestamps_test)
    
    # Tracer avec un style similaire à votre exemple original
    plt.plot(timestamps_test, y_test_real, color='blue', linewidth=2, 
             label='Target', alpha=0.8, marker='o', markersize=3)
    
    plt.plot(timestamps_test, predictions_real, color='black', linewidth=2, 
             label='Prediction', alpha=0.9, marker='s', markersize=3)
    
    # Remplir la zone entre les courbes pour visualiser l'erreur
    plt.fill_between(timestamps_test, y_test_real, predictions_real, 
                     alpha=0.2, color='red', label='Prediction Error')
    
    # Configuration similaire à votre exemple
    plt.title('LSTM Price Prediction - Test Window Detail', fontsize=16, fontweight='bold')
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Price (USDT)', fontsize=12)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Stats sur le graphique
    rmse = np.sqrt(np.mean((y_test_real - predictions_real)**2))
    mae = np.mean(np.abs(y_test_real - predictions_real))
    
    stats_text = f'RMSE: {rmse:.4f}\nMAE: {mae:.4f}'
    plt.text(0.98, 0.02, stats_text, transform=plt.gca().transAxes, 
             fontsize=10, ha='right', va='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plt.savefig('ethusdt_prediction_focus.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Focused prediction plot saved as 'ethusdt_prediction_focus.png'")

def create_comprehensive_analysis(df, timestamps_train, timestamps_val, timestamps_test, 
                                y_train_real, y_val_real, y_test_real, predictions_real, 
                                train_losses, val_losses):
    """Analyse comprehensive avec 4 graphiques"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # 1. Vue d'ensemble temporelle
    timestamps_train = pd.to_datetime(timestamps_train)
    timestamps_val = pd.to_datetime(timestamps_val)
    timestamps_test = pd.to_datetime(timestamps_test)
    
    axes[0, 0].plot(timestamps_train, y_train_real, color='gray', alpha=0.6, linewidth=1, label='Train')
    axes[0, 0].plot(timestamps_val, y_val_real, color='orange', alpha=0.8, linewidth=1.5, label='Val')
    axes[0, 0].plot(timestamps_test, y_test_real, color='blue', linewidth=2, label='Test Actual')
    axes[0, 0].plot(timestamps_test, predictions_real, color='red', linewidth=2, label='Predictions')
    axes[0, 0].set_title('Complete Timeline Overview', fontweight='bold')
    axes[0, 0].set_ylabel('Price (USDT)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Zoom sur prédictions
    axes[0, 1].plot(timestamps_test, y_test_real, 'b-', linewidth=2, label='Actual', marker='o', markersize=4)
    axes[0, 1].plot(timestamps_test, predictions_real, 'r-', linewidth=2, label='Predicted', marker='s', markersize=4)
    axes[0, 1].set_title('Prediction Detail View', fontweight='bold')
    axes[0, 1].set_ylabel('Price (USDT)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Courbes de loss
    axes[1, 0].plot(train_losses, 'g-', linewidth=2, label='Training Loss', alpha=0.8)
    axes[1, 0].plot(val_losses, 'orange', linewidth=2, label='Validation Loss', alpha=0.8)
    axes[1, 0].set_title('Training Progress', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss (MSE)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')  # Échelle log pour mieux voir la convergence
    
    # 4. Analyse des erreurs
    errors = predictions_real - y_test_real
    axes[1, 1].hist(errors, bins=30, alpha=0.7, color='purple', edgecolor='black')
    axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[1, 1].axvline(x=np.mean(errors), color='green', linestyle='--', linewidth=2, 
                       label=f'Mean: {np.mean(errors):.4f}')
    axes[1, 1].set_title('Prediction Error Distribution', fontweight='bold')
    axes[1, 1].set_xlabel('Error (USDT)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ethusdt_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Comprehensive analysis saved as 'ethusdt_comprehensive_analysis.png'")

# ================================================================================================
# 6. FONCTION PRINCIPALE AMÉLIORÉE
# ================================================================================================

def main():
    print("LSTM ETHUSDT - Enhanced Visualization Analysis")
    print("=" * 60)
    
    # 1. Charger les données
    df = load_data_simple('binance-trades-__20250804_234606_pretty.json')
    
    if len(df) < 100:
        print("Pas assez de données!")
        return
    
    # 2. Créer les features
    df = create_features_with_time(df)
    
    # 3. Créer les séquences avec timestamps
    SEQ_LENGTH = 20
    X, y, timestamps_seq, feature_scaler, price_scaler, feature_names = create_sequences_with_timestamps(
        df, SEQ_LENGTH
    )
    
    if len(X) < 50:
        print("Pas assez de séquences!")
        return
    
    # 4. Split des données avec préservation des timestamps
    train_size = int(0.7 * len(X))
    val_size = int(0.15 * len(X))
    
    # Données
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    # Timestamps correspondants
    timestamps_train = timestamps_seq[:train_size]
    timestamps_val = timestamps_seq[train_size:train_size + val_size] 
    timestamps_test = timestamps_seq[train_size + val_size:]
    
    print(f"Data splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # 5. Convertir en tenseurs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    X_train = torch.FloatTensor(X_train).to(device)
    y_train = torch.FloatTensor(y_train).to(device)
    X_val = torch.FloatTensor(X_val).to(device)
    y_val = torch.FloatTensor(y_val).to(device)
    X_test = torch.FloatTensor(X_test).to(device)
    y_test = torch.FloatTensor(y_test).to(device)
    
    # 6. Créer et entraîner le modèle
    input_size = X.shape[2]
    model = PriceLSTM(input_size=input_size, hidden_size=64, num_layers=2).to(device)
    
    print(f"Model architecture: {input_size} features → LSTM(64x2) → Dense → 1")
    
    train_losses, val_losses = train_model(
        model, X_train, y_train, X_val, y_val, epochs=50
    )
    
    # 7. Évaluation et dénormalisation
    print("Evaluating model and preparing visualizations...")
    model.eval()
    
    with torch.no_grad():
        # Prédictions sur toutes les phases
        train_pred_scaled = model(X_train).cpu().numpy().squeeze()
        val_pred_scaled = model(X_val).cpu().numpy().squeeze()
        test_pred_scaled = model(X_test).cpu().numpy().squeeze()
        
        # Targets
        y_train_scaled = y_train.cpu().numpy()
        y_val_scaled = y_val.cpu().numpy()
        y_test_scaled = y_test.cpu().numpy()
    
    # Dénormalisation
    y_train_real = price_scaler.inverse_transform(y_train_scaled.reshape(-1, 1)).flatten()
    y_val_real = price_scaler.inverse_transform(y_val_scaled.reshape(-1, 1)).flatten()
    y_test_real = price_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    
    train_pred_real = price_scaler.inverse_transform(train_pred_scaled.reshape(-1, 1)).flatten()
    val_pred_real = price_scaler.inverse_transform(val_pred_scaled.reshape(-1, 1)).flatten()  
    test_pred_real = price_scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).flatten()
    
    # 8. Métriques
    rmse = np.sqrt(mean_squared_error(y_test_real, test_pred_real))
    mae = mean_absolute_error(y_test_real, test_pred_real)
    mape = np.mean(np.abs((y_test_real - test_pred_real) / y_test_real)) * 100
    
    print(f"\n📈 FINAL PERFORMANCE METRICS:")
    print(f"   RMSE: {rmse:.4f} USDT")
    print(f"   MAE:  {mae:.4f} USDT")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   Test price range: {y_test_real.min():.2f} - {y_test_real.max():.2f} USDT")
    
    # 9. Créer toutes les visualisations
    print("\n📊 Creating enhanced visualizations...")
    
    # Graphique principal amélioré
    plot_improved_price_history(df, timestamps_train, timestamps_val, timestamps_test,
                               y_train_real, y_val_real, y_test_real, test_pred_real)
    
    # Vue focalisée sur les prédictions
    plot_focused_prediction_window(timestamps_test, y_test_real, test_pred_real)
    
    # Analyse comprehensive
    create_comprehensive_analysis(df, timestamps_train, timestamps_val, timestamps_test,
                                y_train_real, y_val_real, y_test_real, test_pred_real,
                                train_losses, val_losses)
    
    # 10. Sauvegarder le modèle complet
    torch.save({
        'model_state_dict': model.state_dict(),
        'feature_scaler': feature_scaler,
        'price_scaler': price_scaler,
        'feature_names': feature_names,
        'seq_length': SEQ_LENGTH,
        'metrics': {'rmse': rmse, 'mae': mae, 'mape': mape},
        'train_losses': train_losses,
        'val_losses': val_losses
    }, 'ethusdt_enhanced_model.pt')
    
    print("✅ Enhanced model saved as 'ethusdt_enhanced_model.pt'")
    print("🎉 Enhanced analysis completed with improved visualizations!")

if __name__ == "__main__":
    main()