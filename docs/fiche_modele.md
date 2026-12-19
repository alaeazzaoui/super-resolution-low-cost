# Fiche du modèle

## 1. Vue d'ensemble

| Élément | Valeur |
|---|---|
| Tâche | Super-résolution d'image unique, facteur ×4 |
| Architectures | EDSR léger : 8 blocs résiduels, 64 canaux, agrandissement par `PixelShuffle` (2 étapes ×2), 0,9 M de paramètres. Les GAN réutilisent ce générateur. Diffusion : U-Net compact sans attention, 14,1 M de paramètres |
| Entrée | Image RGB basse résolution (valeurs entre 0 et 1) |
| Sortie | Image RGB haute résolution, 4 fois plus grande en largeur et en hauteur |
| Cadre | Projet académique, EMSI Rabat |

## 2. Entraînement

| Paramètre | EDSR léger | GAN v1 | GAN v2 | Diffusion légère |
|---|---|---|---|---|
| Données | 300 images DIV2K, patches 128 × 128 | Identiques | Identiques | Identiques |
| Initialisation | Aléatoire | EDSR léger | EDSR léger | Aléatoire |
| Taille de lot | 16 | 16 | 16 | 16 |
| Optimiseur | Adam, 2e-4 | Adam, 1e-4 (G et D) | Adam, 1e-4 (G et D) | AdamW, 2e-4, précision mixte, EMA 0,999 |
| Perte | L1 | 0,01 × L1 + perceptuelle VGG19 + 0,005 × adversariale | 1 × L1 + 0,1 × perceptuelle + 0,001 × adversariale | Erreur quadratique sur v (v-prediction) |
| Discriminateur | — | Convolutif | Convolutif, normalisation spectrale | — |
| Durée | 10 époques | 10 époques | 20 époques | 20 000 itérations (environ 2 h 40) |
| Matériel | GPU T4 (Google Colab) | GPU T4 | GPU T4 | GPU T4, 5,4 Go de VRAM en entraînement |

Diffusion : le réseau génère le résidu HR − bicubique, multiplié par 8 (écart-type mesuré du résidu : 0,0425), planning cosinus sur 1 000 pas, génération DDIM en 5 à 50 étapes.

## 3. Performances

Images entières, ×4. Temps et mémoire mesurés sur le même GPU T4 : voir `README.md`.

| Méthode | Set5 PSNR | Set5 SSIM | Set5 LPIPS | Set14 PSNR | Set14 SSIM | Set14 LPIPS |
|---|---|---|---|---|---|---|
| Bicubique | 26,886 | 0,7940 | 0,3419 | 24,356 | 0,6909 | 0,4433 |
| EDSR léger | 27,856 | 0,8204 | 0,2739 | 25,044 | 0,7189 | 0,3831 |
| GAN v1 | 24,587 | 0,6934 | 0,1759 | 22,915 | 0,6302 | 0,2766 |
| GAN v2 | 27,690 | 0,8159 | 0,1839 | 24,961 | 0,7162 | 0,2830 |
| Diffusion (20 étapes) | 27,830 | 0,8311 | 0,1076 | 24,827 | 0,7040 | 0,1784 |

Détails, validation et temps : `README.md` et `results/comparaison.csv`.

## 4. Usages prévus

- Démonstration pédagogique de la super-résolution.
- Comparaison de méthodes (bicubique, réseau convolutif, GAN, diffusion).

## 5. Usages déconseillés

- Analyse d'images où l'exactitude des détails est critique : imagerie médicale, preuve judiciaire, identification de personnes, lecture de plaques ou de textes.
- Tout usage présentant l'image agrandie comme une reproduction fidèle de la scène réelle.

## 6. Limites connues

- Entraînement court et sur un petit jeu de données (300 images) : gain modeste d'EDSR par rapport au bicubique.
- Budgets inégaux : la diffusion a 15 fois plus de paramètres et a été entraînée plus longtemps que les autres modèles.
- La diffusion est lente : 20 passages du réseau par image (2,1 s par image de Set5 sur GPU T4, contre 12 ms pour EDSR).
- Un seul entraînement par modèle : pas d'estimation de la variabilité des résultats.
- Les GAN et la diffusion peuvent produire des textures plausibles mais inexactes (voir `docs/catalogue.md` et `docs/ethique.md`).
- Mesure de la mémoire GPU incluant le réseau LPIPS chargé sur le GPU (environ 150 Mo).

## 7. Fichiers

Les points de sauvegarde (`edsr_light.pt`, `gan_g.pt`, `gan_d.pt`, `gan_v2_g.pt`, `gan_v2_state.pt`, `diffusion_ema.pt`, `diffusion_state.pt`) sont conservés sur Google Drive et ne sont pas versionnés dans Git.