# Super-résolution à faible coût

Projet d'IA générative visuelle : agrandir une image basse résolution (×4) en limitant les détails inventés, avec un budget GPU de 12 Go de VRAM maximum (Google Colab).

Auteurs : Alae AZZAOUI et Saad BERRHOUT, EMSI Rabat (5e année, Intelligence Artificielle et Data Science).

## 1. Objectifs

- Créer des paires basse et haute résolution à partir d'images haute résolution.
- Comparer quatre approches : agrandissement bicubique, réseau convolutif simple, GAN et diffusion légère.
- Mesurer la qualité (PSNR, SSIM, LPIPS), la vitesse et la mémoire.
- Constituer un catalogue de cas où le modèle invente des structures.

## 2. Structure du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | Notebooks numérotés : données, baseline, modèle, évaluation, démo |
| `src/` | Code réutilisable : dataset, modèles, pertes, métriques, évaluation |
| `configs/` | Paramètres des expériences |
| `data/` | Fiche des données et script de téléchargement (aucune donnée lourde) |
| `results/` | Tableaux de métriques, figures et exemples générés |
| `demo/` | Application de démonstration |
| `report/` | Rapport final |
| `docs/` | Licences, fiche du modèle, réflexion éthique |

## 3. Données

- Entraînement : 300 images de DIV2K (haute résolution), choisies aléatoirement (graine 42).
- Validation : 50 images de DIV2K (validation).
- Test : Set5 (5 images) et Set14 (14 images), versions haute résolution issues des jeux Hugging Face `eugenesiow/Set5` et `eugenesiow/Set14`. Les versions basse résolution sont recréées par réduction bicubique ×4, comme à l'entraînement. Évaluation sur images entières recadrées à un multiple de 4, sans mélange avec l'entraînement.
- Patches haute résolution de 128 × 128 extraits à la volée, versions basse résolution obtenues par réduction bicubique ×4 (32 × 32).

Détails et licences : voir `docs/fiche_donnees.md`.

## 4. Installation et exécution

L'entraînement s'effectue sur Google Colab (GPU T4). Le code est écrit dans ce dépôt et exécuté depuis Colab.

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/alaeazzaoui/super-resolution-low-cost.git
%cd super-resolution-low-cost
!pip install -q -r requirements.txt
```

Les données et les points de sauvegarde des modèles sont conservés sur Google Drive (`MyDrive/sr_project/`) et ne sont jamais versionnés dans Git.

## 5. Méthodes

| Méthode | Description |
|---|---|
| Bicubique | Interpolation bicubique, référence de comparaison |
| EDSR léger | Réseau résiduel (8 blocs, 64 canaux, 0,9 M de paramètres), `PixelShuffle`, perte L1, 10 époques |
| GAN v1 | EDSR affiné avec un discriminateur : 0,01 × L1 + perte perceptuelle VGG19 + 0,005 × perte adversariale, 10 époques |
| GAN v2 | Pertes rééquilibrées : 1 × L1 + 0,1 × perceptuelle + 0,001 × adversariale, discriminateur à normalisation spectrale, 20 époques |
| Diffusion légère | Inspirée de SR3 : U-Net compact (14,1 M de paramètres) qui génère le résidu HR − bicubique, conditionné par l'image bicubique. Planning cosinus (T = 1 000), v-prediction, poids EMA, génération DDIM en 5 à 50 étapes, 20 000 itérations (`src/diffusion.py`) |

## 6. Résultats

Un PSNR et un SSIM élevés indiquent une meilleure fidélité à l'image attendue, un LPIPS bas indique une meilleure proximité visuelle perçue. Tableau complet : `results/comparaison.csv`.

### 6.1 Images entières (Set5 et Set14, ×4)

| Jeu | Méthode | PSNR (dB) | SSIM | LPIPS | Temps par image (ms) | Mémoire GPU (Mo) |
|---|---|---|---|---|---|---|
| Set5 | Bicubique | 26,886 | 0,7940 | 0,3419 | 0,3 | 147,2 |
| Set5 | EDSR léger | 27,856 | 0,8204 | 0,2739 | 11,8 | 218,1 |
| Set5 | GAN v1 | 24,587 | 0,6934 | 0,1759 | 9,3 | 218,1 |
| Set5 | GAN v2 | 27,690 | 0,8159 | 0,1839 | 9,2 | 218,1 |
| Set5 | Diffusion (20 étapes) | 27,830 | 0,8311 | **0,1076** | 2 108,8 | 979,5 |
| Set14 | Bicubique | 24,355 | 0,6909 | 0,4433 | 0,5 | 187,9 |
| Set14 | EDSR léger | 25,044 | 0,7189 | 0,3831 | 18,1 | 300,3 |
| Set14 | GAN v1 | 22,915 | 0,6302 | 0,2766 | 17,4 | 300,3 |
| Set14 | GAN v2 | 24,961 | 0,7162 | 0,2830 | 17,4 | 300,3 |
| Set14 | Diffusion (20 étapes) | 24,827 | 0,7040 | **0,1784** | 4 530,5 | 1 499,9 |

Mesures sur le même GPU Tesla T4 (Colab), temps moyen par image après une passe de chauffe, pic de mémoire allouée sur le jeu (réseau LPIPS inclus, d'où environ 150 Mo même pour le bicubique). Détail : `results/mesures_gpu_t4.json`.

### 6.2 Validation (50 patches centraux de 128 × 128, GPU T4)

| Méthode | PSNR (dB) | SSIM | LPIPS | Temps par patch (ms) |
|---|---|---|---|---|
| Bicubique (CPU) | 25,881 | 0,7122 | 0,456 | 1,7 |
| EDSR léger | 26,407 | 0,7428 | 0,384 | 2,9 |
| GAN v1 | 23,949 | 0,6488 | 0,259 | 2,4 |
| GAN v2 | 26,203 | 0,7339 | 0,264 | 2,9 |
| Diffusion, 5 étapes | 26,944 | 0,7594 | 0,233 | 83 |
| Diffusion, 10 étapes | 26,222 | 0,7302 | 0,178 | 164 |
| Diffusion, 20 étapes | 25,619 | 0,7045 | 0,164 | 341 |
| Diffusion, 50 étapes | 25,145 | 0,6823 | 0,164 | 919 |

### 6.3 Principaux constats

- **GAN v1 → v2** : la chute de PSNR du GAN v1 venait surtout du déséquilibre des pertes, qui laissait dériver les couleurs (biais moyen par canal de 0,024 contre 0,002 pour EDSR sur Set5). Le GAN v2 garde presque la fidélité d'EDSR (−0,1 à −0,2 dB) avec un LPIPS proche du GAN v1.
- **Diffusion** : meilleur LPIPS du projet (0,108 sur Set5) avec un PSNR proche d'EDSR. Plus le nombre d'étapes augmente, plus le LPIPS baisse et plus le PSNR baisse : c'est le compromis distorsion / perception. Le gain s'arrête vers 20 étapes ; 50 étapes coûtent 2,7 fois plus pour le même LPIPS.
- **Détails inventés** : en tirant plusieurs variantes de la diffusion, l'écart-type entre tirages se concentre sur les textures fines et les contours, aux mêmes endroits que l'erreur réelle. Voir `docs/catalogue.md`.

### 6.4 Précautions

- La diffusion (20 étapes) est environ 180 à 250 fois plus lente qu'EDSR sur images entières (2,1 s contre 11,8 ms par image de Set5 sur T4).
- Budgets différents : la diffusion a 15 fois plus de paramètres et a été entraînée plus longtemps qu'EDSR et le GAN. Une partie de l'écart vient de ce budget, pas seulement de la méthode.
- Métriques en RGB sur l'image entière : non comparables aux valeurs publiées, qui utilisent en général le canal Y et excluent les bords.
- Un seul entraînement par modèle : pas de barres d'erreur.
- La VRAM mesurée sur la validation inclut le réseau LPIPS.

## 7. Avancement

- [x] Structure du dépôt et environnement Colab
- [x] Préparation des données et dataset de patches
- [x] Baseline bicubique et métriques
- [x] Réseau EDSR léger
- [x] GAN (v1 et v2)
- [x] Évaluation sur Set5 et Set14
- [x] Diffusion légère
- [x] Catalogue des détails inventés (EDSR, GAN v1, GAN v2, diffusion et mesure chiffrée de l'incertitude sur Set5 et Set14)
- [x] Démonstration interactive (`demo/app.py`, 5 méthodes, zoom, carte d'incertitude) et vidéo (`demo/demo.mp4`)
- [x] Mesure des temps et de la mémoire de toutes les méthodes sur le même GPU
- [x] Rapport (`report/`) et support de soutenance
