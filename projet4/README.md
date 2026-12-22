# Projet 4 — Classification : descripteurs classiques (HOG + LBP + SVM) contre CNN

Module Vision par Ordinateur (M. El Hassouni). Jeu de données : **Fashion-MNIST** (10 classes de vêtements, images 28×28 en niveaux de gris).
Question : à partir de quelle quantité de données un CNN entraîné depuis zéro dépasse-t-il un pipeline à descripteurs manuels, et à quel coût ?

## Résultats principaux (test, 10 000 images, macro-F1 en %)
| Données d'apprentissage | HOG+LBP+SVM | CNN sans augmentation | CNN avec augmentation |
|---|---|---|---|
| 10 % | 84,6 | 85,0 | 79,1 |
| 25 % | 86,5 | 88,3 | 85,7 |
| 50 % | 88,0 | 90,1 | 87,9 |
| 100 % | 88,7 | **91,2** | 89,5 |

Détails, coûts de calcul, ablations, robustesse : `outputs/metrics/results.csv`, `outputs/metrics/robustesse.csv` et `report/rapport.pdf`.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```
Versions utilisées pour les résultats : Python 3.12, PyTorch 2.15 (CPU), scikit-learn 1.10, scikit-image 0.26.
Les données sont téléchargées automatiquement (dépôt GitHub officiel de Fashion-MNIST) dans `data/`.

## Reproduire les résultats (graine fixée : 42)
```bash
python -m src.explore                                   # exploration, découpage 50k/10k/10k sauvegardé
# 1) pipeline classique (HOG+LBP+SVM)
python -m src.classical_baseline --compare              # choix du classifieur sur la validation (25 %)
for f in 0.1 0.25 0.5 1.0; do python -m src.classical_baseline --fraction $f; done
# 2) CNN : 4 fractions x avec/sans augmentation
for f in 0.1 0.25 0.5 1.0; do
  python -m src.train --fraction $f --no-augment --name cnn_f$(python -c "print(int($f*100))")_noaug
  python -m src.train --fraction $f --augment    --name cnn_f$(python -c "print(int($f*100))")_aug
done
# 3) ablations (25 % des données, sans augmentation)
python -m src.train --fraction 0.25 --no-augment --no-bn     --name abl_nobn
python -m src.train --fraction 0.25 --no-augment --dropout 0 --name abl_nodrop
python -m src.train --fraction 0.25 --no-augment --depth 2   --name abl_depth2
# 4) tableau final, figures, Grad-CAM, robustesse, échecs
python -m src.evaluate
# 5) démonstration (sans réentraînement)
streamlit run app/app.py
```
Remarque : `--time-budget 240` permet d'interrompre/reprendre un entraînement long sur un CPU lent (la même commande reprend là où elle s'est arrêtée).
Durées sur 1 cœur CPU : SVM 100 % ≈ 90 s (≈ 3 min avec la recherche de C), CNN 100 % ≈ 200 s.

## Règles expérimentales respectées
- Découpage train/val/test unique et sauvegardé (`outputs/metrics/split.json`), identique pour toutes les méthodes ; aucun doublon train/val/test vérifié (`outputs/metrics/exploration.json`).
- Hyperparamètres (C du SVM, meilleure époque du CNN, choix du CNN principal) sélectionnés sur la **validation** ; test évalué une seule fois par modèle, après sélection.
- Standardisation des descripteurs apprise sur le sous-ensemble d'apprentissage uniquement.
- Sous-ensembles 10/25/50/100 % stratifiés et emboîtés, identiques pour toutes les méthodes.
- Coûts rapportés : paramètres / vecteurs de support, taille sur disque, temps d'entraînement, latence CPU par image.

## Structure
```
configs/default.yaml   paramètres      src/       datasets, models, classical_baseline, train, evaluate, gradcam, inference, explore, utils
notebooks/             exploration + résultats    app/app.py  démo Streamlit
outputs/               figures/ checkpoints/ metrics/    report/rapport.pdf   rapport technique
```
Limites connues : une seule graine (pas d'écart-type entre graines), 10 époques seulement, transfert d'apprentissage non réalisé (extension facultative), robustesse mesurée sur les 2 000 premières images de test.
