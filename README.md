# Pokédex — application web (PWA)

Site statique : il suffit de servir ce dossier en HTTPS (GitHub Pages, Netlify, Cloudflare Pages…).

- `index.html` : toute l'application (liste, fiches, évolutions, scanner).
- `pokedex.json`, `evolutions.json` : la base (régénérée depuis /mnt/project-files/base-de-donnees/ par `tools/build_site.py`, qui ajoute le champ `im` = [planche, case]).
- `img/sN.webp` (240 px) et `img/tN.webp` (96 px) : planches de 10×10 artworks officiels (dépôt PokeAPI/sprites).
- `manifest.webmanifest`, `icons/`, `sw.js` : installation sur l'écran d'accueil et fonctionnement hors ligne.

Scan : caméra en direct (getUserMedia) ou photo de la galerie, puis reconnaissance par Google Gemini (clé gratuite) ou Claude (clé payante). La clé est saisie dans l'application et reste dans le stockage local de l'appareil : elle n'est jamais dans le code.
