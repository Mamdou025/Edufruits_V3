"""
training_info.py - Ce que l'application sait de l'entraînement du modèle.

Les valeurs viennent de scripts/train_edufruitsV3.py : si l'entraînement change,
mettre ce fichier à jour en même temps, puis relancer scripts/evaluate_models.py.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "data" / "raw" / "fruits-360"
MODELS_DIR = REPO_ROOT / "models"

CLASSES = ["Pomme", "Banane", "Avocat", "Concombre", "Citron"]
ABBR = ["Po", "Ba", "Av", "Co", "Ci"]  # étiquettes courtes (en-têtes de tableau)

# Variétés fruits-360 regroupées dans chacune des 5 classes (class_mappings_v3 du script)
CLASS_MAPPING = {
    "Pomme": ["Apple Red 1", "Apple Golden 2", "Apple Braeburn 1", "Apple Granny Smith 1"],
    "Banane": ["Banana 1", "Banana 3", "Banana 4", "Banana Lady Finger 1"],
    "Avocat": ["Avocado 1", "Avocado Black 1", "Avocado Green 1", "Avocado ripe 1"],
    "Concombre": ["Cucumber 11", "Cucumber 1", "Cucumber 4", "Cucumber 3"],
    "Citron": ["Lemon 1", "Lemon Meyer 1"],
}

# Augmentation appliquée aux images d'entraînement (ImageDataGenerator du script)
AUGMENTATION = {
    "rotation_range": 40,           # rotation aléatoire jusqu'à ±40°
    "width_shift_range": 0.3,       # décalage horizontal jusqu'à 30 %
    "height_shift_range": 0.3,      # décalage vertical jusqu'à 30 %
    "shear_range": 0.3,             # cisaillement
    "zoom_range": 0.3,              # zoom de 70 % à 130 %
    "horizontal_flip": True,
    "vertical_flip": True,
    "brightness_range": [0.4, 1.6],  # luminosité de 40 % à 160 %
    "channel_shift_range": 0.2,     # léger décalage des couleurs
}

TRAINING = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "batch_size": 32,
    "max_epochs": 50,
    "early_stopping_patience": 15,     # arrêt si la validation ne progresse plus pendant 15 époques
    "reduce_lr_factor": 0.5,           # taux d'apprentissage divisé par 2...
    "reduce_lr_patience": 7,           # ... après 7 époques sans progrès
    "loss": "categorical_crossentropy",
}

# Vraies photos de téléphone (hors jeu de données) et leur fruit réel
REAL_PHOTOS = [
    ("imagesexternes/IMG_0607.jpeg", "Citron"),
    ("imagesexternes/IMG_0608.jpeg", "Citron"),
    ("imagesexternes/IMG_0609.jpeg", "Citron"),
    ("imagesexternes/IMG_0618.jpeg", "Avocat"),
    ("imagesexternes/IMG_0619.jpeg", "Avocat"),
    ("imagesexternes/IMG_0622.jpeg", "Avocat"),
    ("imagesexternes/IMG_0623.jpeg", "Banane"),
]


def image_paths(split, fruit):
    """Toutes les images d'un fruit (toutes variétés) pour 'Training' ou 'Test'."""
    return sorted(p for variety in CLASS_MAPPING[fruit]
                  for p in (DATASET_DIR / split / variety).glob("*.jpg"))


def history_path(model_file):
    """Courbes d'apprentissage enregistrées par scripts/train_edufruitsV3.py."""
    return MODELS_DIR / (Path(model_file).stem + ".history.json")


def eval_path(model_file):
    """Fichier de résultats associé à un modèle : models/<nom>.eval.json."""
    return MODELS_DIR / (Path(model_file).stem + ".eval.json")


# ---------------------------------------------------------------------------
# Le parcours du projet (repris du rapport de projet et des travaux notés TN1-TN3)
# ---------------------------------------------------------------------------

VERSIONS = [
    {"tag": "V1", "date": "mai 2025", "title": "Le modèle trop parfait", "tone": "ko",
     "score": "100 %", "real": "rien de reconnu",
     "what": "Un petit CNN : 2 couches de convolution, Flatten, 2 couches denses. 100 % de bonnes "
             "réponses en 30 époques.",
     "problem": "Un découpage <code>train_test_split()</code> refait sur un jeu de données déjà séparé en "
                "Training/Test : les mêmes fruits se retrouvaient des deux côtés (<b>fuite de données</b>). "
                "Sur de vraies photos, le modèle ne reconnaissait rien.",
     "next": "Refaire la séparation des données et se méfier des chiffres parfaits."},
    {"tag": "V2", "date": "juin 2025", "title": "Plus solide, encore trompeur", "tone": "warn",
     "score": "≈ 100 %", "real": "pas mieux",
     "what": "Ajout de BatchNormalization, Dropout, régularisation L2 et Global Average Pooling. "
             "Respect des dossiers Training/ et Test/. Apprentissage plus stable, chiffres toujours parfaits.",
     "problem": "Pour équilibrer les fruits, des images avaient été <b>supprimées</b> (même nombre par classe) : "
                "moins d'exemples, moins de variété. Les bons chiffres ne se retrouvaient pas en conditions réelles.",
     "next": "Garder toutes les images et rééquilibrer autrement."},
    {"tag": "V3", "date": "juin-juillet 2025", "title": "Le modèle de cette page", "tone": "ok",
     "score": None, "real": None,  # remplis avec les résultats mesurés
     "what": "19 variétés regroupées en 5 fruits, 4 blocs de convolution, <b>poids par classe</b> au lieu de "
             "supprimer des images, augmentation forte, tests sur de vraies photos.",
     "problem": "Reste fragile hors du jeu de données : fond, ombre et cadrage changent tout "
                "(voir les citrons ratés dans l'onglet Résultats).",
     "next": None},
]

FRUIT_PLANS = [
    ("Plan de départ", ["Pomme", "Banane", "Kiwi", "Citron", "Pêche"],
     "Pas assez d'images de kiwi, trop de pommes."),
    ("Version intermédiaire", ["Pomme", "Banane", "Tomate", "Concombre", "Citron"],
     "Le kiwi et la tomate, ronds et peu nombreux, se confondaient avec le citron."),
    ("Version finale", ["Pomme", "Banane", "Avocat", "Concombre", "Citron"],
     "Cinq fruits aux formes et couleurs bien distinctes."),
]

# (date, heures, activité) - journal des activités du rapport de projet
JOURNAL = [
    ("2025-05-05", "15 h+", "Lectures et vidéos sur les CNN, exploration de Fruits-360, premiers regroupements de fruits."),
    ("2025-05-10", "10 h+", "Premier modèle (V1), entraîné en local. Résultats « trop parfaits »."),
    ("2025-05-16", "10 h+", "Surapprentissage et fuite de données détectés : séparation train/test et nettoyage refaits."),
    ("2025-05-23", "10 h+", "Rapport 1, plan du projet, réflexion sur la partie pédagogique de l'interface."),
    ("2025-06-05", "5 h", "Modèle V2 : BatchNormalization, Dropout, L2. Apprentissage plus stable."),
    ("2025-06-08", "3 h", "Jeu de données unifié (V3), poids par classe, validation sur des images externes."),
    ("2025-06-15", "6 h", "Dépôt GitHub, arborescence simplifiée (après être reparti de zéro)."),
    ("2025-06-27", "10 h+", "Mise en ligne sur Streamlit Cloud : taille du modèle, dépendances, versions de TensorFlow."),
    ("2025-07-01", "4 h", "Interface : couleurs, tailles, légendes, explications des blocs du CNN."),
    ("2025-07-02", "10 h+", "Rapports 2, 3 et 4, courbes et diagramme de Gantt."),
]
JOURNAL_HOURS = 83  # somme des heures minimales du journal

LESSONS = [
    ("Les chiffres peuvent mentir",
     "100 % de réussite peut cacher une fuite de données. Un résultat parfait est une raison de vérifier, "
     "pas de célébrer."),
    ("Tester hors du jeu de données",
     "La vraie mesure, ce sont des images que le modèle n'a jamais pu voir : photos de téléphone, "
     "autre éclairage, autre fond. C'est pourquoi l'onglet Résultats montre aussi de vraies photos."),
    ("Pondérer plutôt que supprimer",
     "Supprimer des pommes pour équilibrer faisait perdre de l'information. Donner plus de poids aux "
     "fruits rares dans le calcul de l'erreur a mieux marché."),
    ("Rendre les résultats reproductibles",
     "Deux entraînements identiques ne donnaient pas les mêmes courbes (Dropout, initialisation au hasard). "
     "Il faut fixer les graines aléatoires dès le début."),
    ("Mettre en ligne est un projet en soi",
     "TensorFlow incompatible avec Python 3.13, modèle trop lourd, chemins différents dans le cloud : "
     "à anticiper dès le départ."),
    ("Expliquer fait partie du travail",
     "Le rôle d'un data scientist ne s'arrête pas à entraîner un modèle : il faut aussi l'expliquer, le "
     "valider, le documenter et le rendre utile aux autres. C'est le but de cette page."),
]

MAIN_LESSON = ("C'est le principal apprentissage de ce projet. Avec V1, j'obtenais une précision de 100 %… mais le modèle échouait complètement "
               "sur des images réelles. À partir de là, au lieu d'optimiser pour les chiffres, j'ai cherché la "
               "robustesse, la pédagogie et la reproductibilité.")

REDO = [
    "Structurer dès le début un pipeline clair et reproductible (scripts et fonctions modulaires) : "
    "beaucoup de temps a été perdu à refaire la préparation des données et les tests.",
    "Fixer les graines aléatoires dès le premier entraînement.",
    "Anticiper les contraintes de mise en ligne (poids du modèle, compatibilité des dépendances).",
    "Garder un jeu de validation séparé du jeu de test : aujourd'hui, le script d'entraînement utilise le "
    "dossier Test pour choisir le meilleur modèle, ce qui rend le score de test un peu optimiste.",
]
