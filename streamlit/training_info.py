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
EMOJIS = ["🍎", "🍌", "🥑", "🥒", "🍋"]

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


def eval_path(model_file):
    """Fichier de résultats associé à un modèle : models/<nom>.eval.json."""
    return MODELS_DIR / (Path(model_file).stem + ".eval.json")
