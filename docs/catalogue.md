# Catalogue des détails inventés ou perdus

## 1. Méthode

- Images : Set5 et Set14, facteur ×4, version basse résolution créée par réduction bicubique.
- Pour chaque image, la zone zoomée est choisie automatiquement : fenêtre de 64 × 64 pixels où l'erreur absolue du dernier modèle est maximale. Les zooms présentent donc le pire cas de chaque image, pas le comportement moyen.
- Les figures complètes sont dans `results/catalogue/` (EDSR et GAN v1), `results/catalogue_gan_v2/` (avec GAN v2) et `results/catalogue_diffusion/` (cartes d'incertitude de la diffusion).

## 2. Types de défauts observés

| Type | Description |
|---|---|
| Texture lissée | La structure générale est retrouvée, mais le détail fin reste flou |
| Détail perdu | Un élément détruit par la réduction n'est pas restitué |
| Structure inexacte | Le modèle produit des formes nettes mais différentes de la référence |

## 3. Cas observés (EDSR léger)

| Image | PSNR bicubique | PSNR EDSR | Zone | Type | Observation |
|---|---|---|---|---|---|
| `Set5_baby` | 30,64 | 31,58 | Tricot du bonnet | Texture lissée | Mailles verticales retrouvées mais moins contrastées que la référence ; fibres fines non restituées |
| `Set5_bird` | 28,33 | 29,37 | Œil du toucan | Détail perdu | Contours plus nets, mais le reflet blanc de la pupille est absent dans le bicubique comme dans EDSR |
| `Set5_butterfly` | 21,10 | 22,43 | Points de la base de l'aile | Structure inexacte | Taches irrégulières remplacées par des formes plus rondes en anneaux ; erreur concentrée autour de chaque tache |

## 4. Cas du GAN v1

Figures `results/catalogue/` (colonne « GAN », poids `gan_g.pt`). Zone zoomée : pire fenêtre du GAN.

| Image | PSNR EDSR | PSNR GAN v1 | Zone | Type | Observation |
|---|---|---|---|---|---|
| `Set5_baby` | 31,58 | 26,87 | Tricot du bonnet | Texture inventée | Les mailles sont remplacées par une trame régulière en damier, plus nette qu'EDSR mais sans rapport avec le tricot de la référence ; teinte rosée ajoutée |
| `Set5_butterfly` | 22,43 | 19,70 | Points de la base de l'aile | Structure inexacte + couleur | Taches nettes mais entourées de franges vertes et magenta absentes de la référence ; grain ajouté dans les zones sombres |
| `Set14_zebra` | 24,39 | 21,17 | Rayures de la patte | Structure inventée | Rayures nettes mais déplacées et d'orientation différente de la référence, avec franges colorées ; l'erreur suit chaque rayure |

Bilan : le GAN v1 remplace le flou par des textures et des contours nets, mais une partie de ces détails est fausse (position, orientation, couleur). La dérive de couleur est confirmée par la mesure du biais moyen par canal sur Set5 : 0,024 pour le GAN v1 contre 0,002 pour EDSR.

## 5. Cas du GAN v2

Figures `results/catalogue_gan_v2/` (bicubique, EDSR léger, GAN v1 et GAN v2 côte à côte, poids `gan_v2_g.pt`). Zone zoomée : pire fenêtre du GAN v2 ; sur les trois images ci-dessous, elle coïncide avec celle du GAN v1.

| Image | PSNR EDSR | PSNR GAN v1 | PSNR GAN v2 | Zone | Type | Observation |
|---|---|---|---|---|---|---|
| `Set5_baby` | 31,58 | 26,87 | 31,11 | Tricot du bonnet | Texture lissée, légèrement inventée | La teinte rosée et le damier marqué du GAN v1 disparaissent ; texture un peu plus nette qu'EDSR mais toujours en blocs réguliers, sans les boucles du tricot réel |
| `Set5_butterfly` | 22,43 | 19,70 | 22,28 | Points de la base de l'aile | Structure inexacte | Les franges vertes et magenta du GAN v1 ont presque disparu ; taches plus contrastées qu'EDSR, mais toujours plus rondes que les taches irrégulières de la référence ; léger grain dans le noir |
| `Set14_zebra` | 24,39 | 21,17 | 24,20 | Rayures de la patte | Structure inventée | Franges colorées fortement réduites, mais les rayures restent déplacées et d'orientation différente de la référence, comme pour le GAN v1 : l'erreur suit chaque rayure |

Bilan : rééquilibrer les pertes (L1 dominante) corrige la dérive de couleur et ramène le PSNR près d'EDSR (−0,2 à −0,5 dB sur ces images). En revanche, les structures inventées sur les motifs fins et répétitifs (rayures) persistent : le poids L1 limite l'amplitude des détails ajoutés, pas leur exactitude.

## 6. Diffusion : carte d'incertitude

Figures `results/catalogue_diffusion/` (Set5, 20 étapes DDIM).

- Méthode : 8 tirages stochastiques (eta = 1) de la même image basse résolution. L'écart-type par pixel entre les tirages mesure ce que l'entrée ne détermine pas : là où il est élevé, le détail est **inventé** par le modèle.
- Observation : l'écart-type est élevé sur les points et les nervures de l'aile du papillon, les plumes et le bec du toucan, les mailles du bonnet et les cheveux ; il est presque nul sur la peau et les fonds unis. Ces zones coïncident visuellement avec la carte d'erreur réelle.
- Intérêt : contrairement aux GAN, la diffusion fournit elle-même un indicateur des zones où ses détails ne sont pas fiables, sans avoir besoin de l'image de référence.
- Mesure chiffrée sur Set5 (DDIM 20 étapes, η = 1, 4 tirages, erreur de la moyenne des tirages ; `results/diffusion_incertitude_set5.json`) :

| Image | Corrélation incertitude / erreur | Part de l'erreur dans les 10 % de pixels les plus incertains |
|---|---|---|
| baby | 0,52 | 23 % |
| bird | 0,54 | 24 % |
| butterfly | 0,56 | 29 % |
| head | 0,36 | 16 % |
| woman | 0,57 | 32 % |
| **Moyenne** | **0,51** | **25 %** (10 % si l'incertitude n'apportait aucune information) |

- Même mesure sur Set14 (GPU T4 ; `results/diffusion_incertitude_set14.json`) :

| Image | Corrélation incertitude / erreur | Part de l'erreur dans les 10 % de pixels les plus incertains |
|---|---|---|
| baboon | 0,41 | 16 % |
| barbara | 0,32 | 19 % |
| bridge | 0,32 | 16 % |
| coastguard | 0,37 | 18 % |
| comic | 0,43 | 19 % |
| face | 0,36 | 16 % |
| flowers | 0,52 | 24 % |
| foreman | 0,55 | 35 % |
| lenna | 0,54 | 24 % |
| man | 0,45 | 22 % |
| monarch | 0,62 | 37 % |
| pepper | 0,51 | 24 % |
| ppt3 | 0,70 | 56 % |
| zebra | 0,41 | 20 % |
| **Moyenne** | **0,47** | **25 %** |

- La carte est la plus informative sur les contours nets et les motifs réguliers (ppt3 : 0,70 et 56 % ; monarch : 0,62 et 37 %) et la moins informative sur les textures aléatoires très denses (barbara, bridge : environ 0,32), où l'erreur est forte partout.
- Figure : `results/catalogue_diffusion/Set5_butterfly.png` (écart-type entre 8 tirages).

## 7. Conclusion provisoire

- EDSR léger (perte L1) n'invente pas de détails visibles : ses défauts sont des textures lissées, des détails perdus et quelques structures inexactes sur les motifs répétitifs fins.
- Le GAN v1 invente des textures et des structures nettes mais souvent fausses, avec une dérive de couleur.
- Le GAN v2 corrige la dérive de couleur et reste proche d'EDSR en fidélité, mais invente encore des structures sur les motifs répétitifs fins.
- La diffusion obtient le meilleur score perceptuel tout en restant proche d'EDSR en PSNR, et sa variabilité entre tirages localise les détails inventés.
