# Manga Translator Desktop

Version locale du traducteur de manga anglais vers arabe de Ryad Lagdim Soussi.
Une vraie application Windows : une fenetre, un installateur, une icone sur le Bureau. Aucune commande a taper.

## Ce que fait l'application

On ouvre un dossier de chapitre (ou des images), on clique sur Traduire, et pour chaque page :
le texte anglais est detecte, lu, traduit, efface proprement de la bulle, et l'arabe est dessine a sa place.

| Etape | Moteur | Licence | Poids |
|---|---|---|---|
| Lignes de texte | PP-OCRv5 mobile det (ONNX) | Apache 2.0 | 4,6 Mo |
| Lecture du texte | PP-OCRv5 server rec (ONNX) | Apache 2.0 | 80,6 Mo |
| Traduction (en ligne) | Google Translate, meme appel que le site v64 | service public | 0 |
| Traduction (repli hors ligne) | Argos en_ar sur CTranslate2 + SentencePiece | CC-BY 4.0 | 84,4 Mo |
| Effacement | LaMa (ONNX, 512x512) | Apache 2.0 | 198,4 Mo |
| Bulles (option) | comic-text-and-bubble-detector RT-DETR | Apache 2.0 | 10,6 Mo |
| Interface | PySide6 (Qt 6) | LGPL-3.0 | - |

Total des modeles telecharges au premier lancement : 392 245 251 octets (374 Mio).

## Traduction : en ligne d'abord, hors ligne ensuite

L'application appelle le meme point d'entree que le site (translate.googleapis.com) : la qualite est
celle du site. Si l'appel echoue, elle bascule sur Argos et l'interface affiche en clair
"hors ligne, traduction approximative". Ryad doit savoir quand la qualite baisse.

## Installation

1. Telecharger MangaDesk-Setup.exe depuis la page Releases.
2. Double-cliquer, suivre l'assistant. Aucun droit administrateur : tout va dans %LOCALAPPDATA%\MangaDesk.
3. Au premier lancement, l'application telecharge les modeles (374 Mio) avec une barre de progression.
4. Une icone MangaDesk est posee sur le Bureau.

Les modeles sont stockes dans %LOCALAPPDATA%\MangaDesk\models, ou dans le dossier designe par la
variable MANGADESK_MODELS.

## Developpement

    python -m venv venv
    venv/bin/pip install -r requirements.txt
    python -m mangadesk
    python -m mangadesk --selftest
    python -m mangadesk --pipeline-selftest --page tools/test-page.png --out sortie.png

## Tests automatises

.github/workflows/build-windows.yml construit et verifie sur un vrai Windows :

1. --selftest hors ecran (imports, mise en forme arabe, regroupement de lignes, fenetre construite) ;
2. l'executable produit repond a --selftest avec le code 0 ;
3. la fenetre s'ouvre vraiment (titre de fenetre principale non vide) ;
4. l'installateur s'installe en silence et le binaire installe est present ;
5. le pipeline complet tourne sur une page de test generee (tools/make_test_page.py) et dessine au moins une bulle.

Le job echoue si l'un des cinq echoue.

## Structure

    mangadesk/
      app.py         fenetre PySide6
      pipeline.py    une page : detection, lecture, traduction, effacement, dessin
      ocr.py         detecteur de lignes, lecteur PP-OCRv5
      inpaint.py     effacement LaMa
      translate.py   traduction en ligne + repli Argos
      render.py      mise en forme arabe et choix de la taille de police
      words.py       verification de mot apres lecture (liste de 10 000 mots)
      models.py      registre des poids et telechargement
      selftest.py    verifications automatisees
    Installer/       Inno Setup et construction locale
    tools/           page de test libre de droits

## Licence

MIT pour le code. Les modeles gardent leur licence propre, citee dans le tableau ci-dessus.
