# Simple Neural Network for MNIST

## Description
Ce projet implémente un **réseau de neurones simple** en PyTorch pour classer les chiffres manuscrits du dataset **MNIST**.  

Le réseau consiste en une **couche linéaire unique** de 784 entrées (28x28 pixels) vers 10 sorties (les classes de 0 à 9).  
Le projet inclut la gestion des poids (`weights.pth`) pour sauvegarder et réutiliser l’entraînement, ainsi qu’une visualisation des prédictions sur un batch du jeu de test.

> **Projet en cours de développement** : une **couche cachée supplémentaire** doit encore être ajoutée pour améliorer la capacité du modèle et sa précision.


---

## Fonctionnalités actuelles

- Téléchargement automatique du dataset **MNIST** via `torchvision.datasets`
- Normalisation et transformation des images en tenseurs
- Modèle simple : couche linéaire de 784 → 10
- Fonction de test pour mesurer l’**accuracy** sur le jeu de test
- Sauvegarde des poids dans `weights.pth`
- Visualisation des prédictions sur un batch d’images

---

## Installation et utilisation

1. Cloner le dépôt :
```bash
git clone https://github.com/fuuuushina/Simple_Neural_Network_MNIST.git
cd Simple_Neural_Network_MNIST
