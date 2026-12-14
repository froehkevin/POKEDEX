# Pokédex — application web (PWA)

Site statique : il suffit de servir ce dossier en HTTPS (GitHub Pages, Netlify, Cloudflare Pages…).

- `index.html` : toute l'application (liste, fiches, évolutions, scanner).
- `pokedex.json`, `evolutions.json` : la base (régénérée depuis /mnt/project-files/base-de-donnees/ par `tools/build_site.py`, qui ajoute le champ `im` = [planche, case]).
- `img/sN.webp` (240 px) et `img/tN.webp` (96 px) : planches de 10×10 artworks officiels (dépôt PokeAPI/sprites).
- `manifest.webmanifest`, `icons/`, `sw.js` : installation sur l'écran d'accueil et fonctionnement hors ligne.

Scan : caméra en direct (getUserMedia) ou photo de la galerie, puis reconnaissance par Google Gemini (clé gratuite) ou Claude (clé payante). La clé est saisie dans l'application et reste dans le stockage local de l'appareil : elle n'est jamais dans le code.

## Reconnaissance sur l'appareil (sans clé, hors ligne après le premier usage)
- `js/local.js` : ressemblance visuelle avec MobileCLIP-S0 (`models/vision.onnx`, fp16, 22 Mo, exécuté par onnxruntime-web dans `vendor/ort/`) comparée aux empreintes des 1 347 artworks (`models/img.f16`), + lecture du texte par Tesseract.js (`vendor/tesseract/`, français + anglais) pour repérer un nom ou un « N° 0025 ».
- L'IA en ligne (Gemini ou Claude) n'est appelée que si l'appareil n'est pas sûr (confiance < 60 %) et qu'une clé est enregistrée.
- Régénérer : workflow « Préparer la reconnaissance locale » (télécharge le modèle sur la branche `modeles-source`), puis `tools/models/embed.py` pour les empreintes. Le modèle quantifié int8 ne fonctionne pas (0 % de bonnes réponses) : garder le fp16.
