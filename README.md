# LSTM Cryptocurrency Price Prediction Model

Ce projet utilise des réseaux de neurones LSTM (Long Short-Term Memory) pour prédire les prix des cryptomonnaies, particulièrement Bitcoin.

## 📋 Description

Ce modèle d'apprentissage automatique avancé utilise des techniques de deep learning pour analyser les données historiques des cryptomonnaies et faire des prédictions de prix. Le projet comprend :

- **Analyse exploratoire des données** : Visualisation et analyse statistique des données Bitcoin
- **Ingénierie des caractéristiques** : Création d'indicateurs techniques avancés (RSI, MACD, Bollinger Bands, etc.)
- **Architecture LSTM avancée** : Modèle avec couches bidirectionnelles, attention et régularisation
- **Prédictions futures** : Capacité de prédire les prix pour les prochains jours

## 🚀 Fonctionnalités

### Indicateurs Techniques Intégrés
- Moyennes mobiles (MA5, MA10, MA20, MA50)
- Moyennes mobiles exponentielles (EMA12, EMA26)
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- Bandes de Bollinger
- Indicateurs de volatilité
- Analyse du volume
- Momentum et caractéristiques de retard

### Architecture du Modèle
- Couches convolutionnelles 1D pour la détection de motifs
- LSTM bidirectionnels pour une meilleure compréhension du contexte
- Mécanisme d'attention pour se concentrer sur les pas de temps importants
- Normalisation par batch et dropout pour la régularisation
- Optimiseur Adam avec planification du taux d'apprentissage

## 📊 Métriques de Performance

Le modèle est évalué sur plusieurs métriques :
- **RMSE** : Root Mean Square Error
- **MAE** : Mean Absolute Error
- **R²** : Coefficient de détermination
- **MAPE** : Mean Absolute Percentage Error
- **Précision directionnelle** : Capacité à prédire la direction du mouvement des prix

## 📁 Structure du Projet

```
model_LSTM_cryptomonnaie/
├── scriptBT copy.ipynb     # Notebook principal avec le modèle avancé
├── script.ipynb            # Notebook de base
├── script.py               # Version Python du script
├── test_load.py            # Test de chargement des modèles
├── BTCUSDT.csv            # Données Bitcoin (non inclus dans le repo)
├── *.png                   # Graphiques et visualisations générés
└── *.h5                    # Modèles sauvegardés (non inclus dans le repo)
```

## 🛠️ Installation et Utilisation

### Prérequis
```bash
pip install numpy pandas matplotlib seaborn plotly
pip install tensorflow scikit-learn scipy
pip install jupyter notebook
```

### Exécution
1. Clonez ce repository
2. Placez vos données CSV dans le dossier du projet
3. Ouvrez `scriptBT copy.ipynb` dans Jupyter Notebook
4. Exécutez les cellules séquentiellement

## 📈 Résultats

Le modèle LSTM avancé montre des performances significativement améliorées par rapport au modèle de base :
- Utilisation de multiples caractéristiques techniques
- Architecture plus sophistiquée avec attention
- Meilleure précision de prédiction
- Capacité de prédiction sur plusieurs jours

## 🎯 Visualisations

Le projet génère plusieurs types de visualisations :
- Graphiques de prix historiques avec prédictions
- Matrices de corrélation des caractéristiques
- Distributions des erreurs de prédiction
- Analyse de saisonnalité
- Comparaisons de performance entre modèles

## ⚠️ Avertissement

Les prédictions générées par ce modèle sont destinées à des fins d'analyse et d'éducation uniquement. Elles ne doivent pas être utilisées comme conseils financiers pour des décisions d'investissement réelles.

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
- Rapporter des bugs
- Proposer de nouvelles fonctionnalités
- Améliorer la documentation
- Optimiser les performances du modèle

## 📄 Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.

## 👨‍💻 Auteur

**Belahssen Chater**
- GitHub: [@belahssen-chater](https://github.com/belahssen-chater)

---

*Développé avec 💡 pour l'analyse prédictive des cryptomonnaies*
