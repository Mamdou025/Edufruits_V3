#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EduFruit V3 - Application Streamlit Interactive
Visualisation du fonctionnement interne d'un réseau de neurones CNN
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import os
import glob
from pathlib import Path

#importer des illustrations 
import cnn_viz


# Debug the path detection


# Smart path detection with debug
if os.path.exists("images"):
    image_path = "images/"
else:
    image_path = "streamlit/images/"
    

# Import du chargeur CSS
from css_loader import apply_custom_styles

# Configuration de la page
st.set_page_config(
    page_title="EduFruit V3 - Explorateur CNN",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Appliquer les styles CSS
apply_custom_styles()


class EduFruitExplorer:
    def __init__(self):
        self.classes = ['Pomme', 'Banane', 'Avocat', 'Concombre', 'Citron']
        self.class_emojis = ['🍎', '🍌', '🥑', '🥒', '🍋']
        self.model = None
        self.feature_extractor = None
        self.models_dir = self.get_models_directory()
        
    def get_models_directory(self):
        """Obtenir le chemin vers le dossier models dans le root du projet"""
         # Toujours chercher dans le dossier models au niveau racine
        if os.path.exists("models"):
         # Déjà dans le root (Streamlit Cloud)
           models_dir = Path("models")
        else:
         # Dans le dossier streamlit, remonter au root
           models_dir = Path("../models")
    
        print(f"Chemin recherché pour models: {models_dir}")
        print(f"Le dossier models existe: {models_dir.exists()}")
     
        return models_dir
    
    def get_latest_best_model(self):
        """Trouver le dernier modèle contenant 'best' dans le nom avec validation"""
        try:
            if not self.models_dir.exists():
                st.error(f"❌ Dossier models introuvable: {self.models_dir}")
                return None
            
            model_pattern = str(self.models_dir / "*.h5")
            model_files = glob.glob(model_pattern)
            
            if not model_files:
                st.info("ℹ️ Aucun fichier .h5 trouvé")
                return None
            
            # Filtrer seulement les modèles contenant "best" (insensible à la casse)
            best_model_files = []
            for f in model_files:
                filename = os.path.basename(f).lower()
                if "best" in filename:
                    # Vérifier que le fichier n'est pas vide
                    try:
                        size = os.path.getsize(f)
                        if size > 1000:  # Au moins 1KB pour être un modèle valide
                            best_model_files.append(f)
                        else:
                            st.warning(f"⚠️ Fichier 'best' ignoré (trop petit): {os.path.basename(f)} ({size} bytes)")
                    except OSError:
                        st.warning(f"⚠️ Impossible de lire: {os.path.basename(f)}")
            
            if not best_model_files:
                st.info("ℹ️ Aucun modèle 'best' valide trouvé")
                return None
                
            # Retourner le plus récent parmi les modèles "best" valides
            latest_best_model = max(best_model_files, key=os.path.getmtime)
            st.info(f"✅ Meilleur modèle 'best': {os.path.basename(latest_best_model)}")
            return latest_best_model
            
        except Exception as e:
            st.error(f"❌ Erreur lors de la recherche des modèles 'best': {e}")
            return None
    
    def get_latest_model(self):
        """Trouver le dernier modèle dans le dossier models (fallback) avec validation"""
        try:
            if not self.models_dir.exists():
                return None
                
            model_pattern = str(self.models_dir / "*.h5")
            model_files = glob.glob(model_pattern)
            
            if not model_files:
                return None
            
            # Filtrer les fichiers valides (non vides)
            valid_model_files = []
            for f in model_files:
                try:
                    size = os.path.getsize(f)
                    if size > 1000:  # Au moins 1KB
                        valid_model_files.append(f)
                    else:
                        st.warning(f"⚠️ Fichier ignoré (trop petit): {os.path.basename(f)} ({size} bytes)")
                except OSError:
                    st.warning(f"⚠️ Impossible de lire: {os.path.basename(f)}")
            
            if not valid_model_files:
                return None
                
            latest_model = max(valid_model_files, key=os.path.getmtime)
            return latest_model
            
        except Exception as e:
            st.error(f"❌ Erreur lors de la recherche des modèles: {e}")
            return None
    
    def list_available_models(self):
        """Lister tous les modèles disponibles, en priorisant les modèles 'best'"""
        try:
            model_pattern = str(self.models_dir / "*.h5")
            model_files = glob.glob(model_pattern)
            
            if not model_files:
                return []
            
            # Séparer les modèles "best" des autres
            best_models = [f for f in model_files if "best" in os.path.basename(f).lower()]
            other_models = [f for f in model_files if "best" not in os.path.basename(f).lower()]
            
            # Trier chaque groupe par date (plus récent en premier)
            best_models.sort(key=os.path.getmtime, reverse=True)
            other_models.sort(key=os.path.getmtime, reverse=True)
            
            # Combiner: modèles "best" en premier, puis les autres
            all_models = best_models + other_models
            
            return [os.path.basename(f) for f in all_models]
            
        except Exception as e:
            st.error(f"Erreur lors de la liste des modèles: {e}")
            return []
    
    def auto_load_latest_best_model(self):
        """Charger automatiquement le dernier modèle 'best' disponible avec débogage"""
        try:
            st.info("🔍 Recherche de modèles dans le dossier...")
            
            # Debug: Lister tous les fichiers dans le dossier models
            try:
                if self.models_dir.exists():
                    all_files = list(self.models_dir.glob("*"))
                    st.info(f"📁 Dossier models contient {len(all_files)} fichier(s)")
                    
                    h5_files = list(self.models_dir.glob("*.h5"))
                    st.info(f"🎯 Fichiers .h5 trouvés: {len(h5_files)}")
                    
                    if h5_files:
                        for h5_file in h5_files:
                            size = h5_file.stat().st_size
                            st.info(f"   - {h5_file.name}: {size:,} bytes")
                else:
                    st.error(f"❌ Dossier models introuvable: {self.models_dir}")
                    return False
            except Exception as debug_e:
                st.error(f"❌ Erreur lors de l'exploration du dossier: {debug_e}")
                return False
            
            # D'abord essayer de trouver un modèle "best"
            latest_best_model_path = self.get_latest_best_model()
            
            if latest_best_model_path:
                st.info(f" Modèle 'best' trouvé: {os.path.basename(latest_best_model_path)}")
                
                # Vérifier la validité du fichier avant de le charger
                try:
                    file_size = os.path.getsize(latest_best_model_path)
                    if file_size == 0:
                        st.error(f"❌ Le fichier 'best' est vide: {latest_best_model_path}")
                        raise Exception("Fichier vide")
                    
                    st.info(f"📊 Taille du fichier: {file_size:,} bytes")
                    
                except Exception as size_e:
                    st.error(f"❌ Problème avec le fichier 'best': {size_e}")
                    latest_best_model_path = None
                
                if latest_best_model_path:
                    self.model = self.load_model(latest_best_model_path)
                    if self.model:
                        st.success(f" Modèle 'best' chargé automatiquement: {os.path.basename(latest_best_model_path)}")
                        return True
                    else:
                        st.error("❌ Échec du chargement du modèle 'best'")
            
            # Fallback: essayer de charger n'importe quel modèle si aucun "best" n'est trouvé
            st.warning("⚠️ Aucun modèle 'best' valide trouvé, tentative de chargement d'un autre modèle...")
            latest_model_path = self.get_latest_model()
            
            if latest_model_path:
                st.info(f"📁 Modèle alternatif trouvé: {os.path.basename(latest_model_path)}")
                
                # Vérifier la validité du fichier de fallback
                try:
                    file_size = os.path.getsize(latest_model_path)
                    if file_size == 0:
                        st.error(f"❌ Le fichier alternatif est vide: {latest_model_path}")
                        return False
                    
                    st.info(f"📊 Taille du fichier alternatif: {file_size:,} bytes")
                    
                except Exception as size_e:
                    st.error(f"❌ Problème avec le fichier alternatif: {size_e}")
                    return False
                
                self.model = self.load_model(latest_model_path)
                if self.model:
                    st.info(f"📁 Modèle alternatif chargé: {os.path.basename(latest_model_path)}")
                    return True
                else:
                    st.error("❌ Échec du chargement du modèle alternatif")
            else:
                st.warning("⚠️ Aucun modèle (.h5) trouvé dans le dossier models/")
                return False
                    
        except Exception as e:
            st.error(f"❌ Erreur lors du chargement automatique:")
            st.error(f"   Type: {type(e).__name__}")
            st.error(f"   Message: {str(e)}")
            return False
        
    @st.cache_resource
    def load_model(_self, model_path):
        """Charger le modèle entraîné avec gestion d'erreurs robuste"""
        try:
            # Vérifier que le fichier existe et n'est pas vide
            if not os.path.exists(model_path):
                st.error(f"❌ Fichier modèle introuvable: {model_path}")
                return None
            
            file_size = os.path.getsize(model_path)
            if file_size == 0:
                st.error(f"❌ Fichier modèle vide: {model_path}")
                return None
            
            st.info(f"📁 Tentative de chargement: {os.path.basename(model_path)} ({file_size:,} bytes)")
            
            # Essayer de charger le modèle avec différentes approches
            model = None
            
            # Méthode 1: Chargement standard
            try:
                model = load_model(model_path, compile=False)
                st.info("✅ Modèle chargé avec load_model standard")
            except Exception as e1:
                st.warning(f"⚠️ Échec méthode 1: {str(e1)[:100]}...")
                
                # Méthode 2: Chargement sans compilation puis recompilation
                try:
                    model = load_model(model_path, compile=False)
                    model.compile(
                        optimizer='adam',
                        loss='categorical_crossentropy',
                        metrics=['accuracy']
                    )
                    st.info("✅ Modèle chargé sans compilation puis recompilé")
                except Exception as e2:
                    st.warning(f"⚠️ Échec méthode 2: {str(e2)[:100]}...")
                    
                    # Méthode 3: Chargement avec options custom
                    try:
                        model = tf.keras.models.load_model(
                            model_path, 
                            custom_objects=None,
                            compile=False,
                            safe_mode=True
                        )
                        st.info("✅ Modèle chargé avec safe_mode")
                    except Exception as e3:
                        st.error(f"❌ Toutes les méthodes ont échoué:")
                        st.error(f"   - Méthode 1: {str(e1)[:80]}...")
                        st.error(f"   - Méthode 2: {str(e2)[:80]}...")
                        st.error(f"   - Méthode 3: {str(e3)[:80]}...")
                        return None
            
            if model is None:
                st.error("❌ Impossible de charger le modèle")
                return None
            
            # Vérifier la structure du modèle
            try:
                model_info = {
                    'input_shape': model.input_shape if hasattr(model, 'input_shape') else "Inconnu",
                    'output_shape': model.output_shape if hasattr(model, 'output_shape') else "Inconnu",
                    'layers': len(model.layers) if hasattr(model, 'layers') else "Inconnu"
                }
                st.info(f"📊 Structure: {model_info['layers']} couches, entrée: {model_info['input_shape']}")
            except Exception as e:
                st.warning(f"⚠️ Impossible de lire la structure: {e}")
            
            # Test de prédiction factice avec gestion d'erreurs
            try:
                dummy_input = np.random.random((1, 100, 100, 3)).astype('float32')
                test_prediction = model.predict(dummy_input, verbose=0)
                
                if test_prediction is not None and len(test_prediction) > 0:
                    st.success(f"🚀 Modèle opérationnel: {os.path.basename(model_path)}")
                    return model
                else:
                    st.error("❌ La prédiction test a retourné un résultat invalide")
                    return None
                    
            except Exception as e:
                st.warning(f"⚠️ Erreur lors du test de prédiction: {e}")
                st.info("🔄 Le modèle sera utilisé sans test de prédiction")
                return model
                
        except Exception as e:
            st.error(f"❌ Erreur critique lors du chargement du modèle:")
            st.error(f"   Type d'erreur: {type(e).__name__}")
            st.error(f"   Message: {str(e)}")
            st.error(f"   Fichier: {model_path}")
            
            # Informations de débogage supplémentaires
            try:
                st.error(f"   Taille du fichier: {os.path.getsize(model_path):,} bytes")
                st.error(f"   Permissions de lecture: {os.access(model_path, os.R_OK)}")
            except:
                st.error("   Impossible d'obtenir les informations du fichier")
            
            return None
    
    def preprocess_image(self, image):
        """Prétraiter l'image pour le modèle"""
        # Convertir en RGB si nécessaire
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            image = background
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Redimensionner à 100x100
        image = image.resize((100, 100), Image.Resampling.LANCZOS)
        
        # Convertir en array et normaliser
        image_array = np.array(image, dtype=np.float32) / 255.0
        
        # Ajouter dimension batch
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    def apply_preprocessing_filters(self, image):
        """Applique le préprocessing avec visualisation des étapes"""
        results = {}
        
        # 1. Image originale
        results['original'] = image
        
        # 2. Redimensionnement à 100x100
        resized = image.resize((100, 100), Image.Resampling.LANCZOS)
        results['resized'] = resized
        
        # 3. Normalisation de luminosité
        enhancer = ImageEnhance.Brightness(resized)
        brightness_enhanced = enhancer.enhance(1.2)
        results['brightness'] = brightness_enhanced
        
        # 4. Image finale préprocessée
        enhancer = ImageEnhance.Contrast(brightness_enhanced)
        final_preprocessed = enhancer.enhance(1.1)
        results['final'] = final_preprocessed
        
        return results
    
    def apply_conv_filters(self, image, block_number):
        """Applique différents filtres selon le bloc convolutionnel"""
        results = {}
        
        # Convertir en array numpy pour OpenCV
        if isinstance(image, Image.Image):
            img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        else:
            img_array = image
        
        if block_number == 1:
            # Bloc 1: Détection de base (32 filtres)
            # Filtre Sobel horizontal
            sobel_h = cv2.Sobel(img_array, cv2.CV_64F, 0, 1, ksize=3)
            results['Sobel Horizontal'] = Image.fromarray(np.uint8(np.absolute(sobel_h)))
            
            # Filtre Sobel vertical
            sobel_v = cv2.Sobel(img_array, cv2.CV_64F, 1, 0, ksize=3)
            results['Sobel Vertical'] = Image.fromarray(np.uint8(np.absolute(sobel_v)))
            
            # Filtre Laplacien
            laplacian = cv2.Laplacian(img_array, cv2.CV_64F)
            results['Laplacien'] = Image.fromarray(np.uint8(np.absolute(laplacian)))
            
            # Détection de coins
            corners = cv2.cornerHarris(img_array.astype(np.float32), 2, 3, 0.04)
            corners = cv2.dilate(corners, None)
            corners_img = np.zeros_like(img_array)
            corners_img[corners > 0.01 * corners.max()] = 255
            results['Coins Harris'] = Image.fromarray(corners_img)
            
        elif block_number == 2:
            # Bloc 2: Textures et motifs (64 filtres)
            # Filtre Gabor horizontal
            kernel_gabor = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
            gabor_h = cv2.filter2D(img_array, -1, kernel_gabor)
            results['Gabor Horizontal'] = Image.fromarray(np.uint8(np.clip(gabor_h + 128, 0, 255)))
            
            # Filtre diagonal
            kernel_diag = np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=np.float32)
            diagonal = cv2.filter2D(img_array, -1, kernel_diag)
            results['Diagonal'] = Image.fromarray(np.uint8(np.clip(diagonal + 128, 0, 255)))
            
            # Filtre circulaire
            kernel_circle = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
            circle_detect = cv2.filter2D(img_array, -1, kernel_circle)
            results['Circulaire'] = Image.fromarray(np.uint8(np.clip(circle_detect + 128, 0, 255)))
            
            # Lissage gaussien
            gaussian = cv2.GaussianBlur(img_array, (5, 5), 1.0)
            results['Gaussien'] = Image.fromarray(gaussian)
            
        elif block_number == 3:
            # Bloc 3: Formes complexes (128 filtres)
            # Détection Canny
            edges = cv2.Canny(img_array, 50, 150)
            results['Canny'] = Image.fromarray(edges)
            
            # Morphologie
            kernel = np.ones((5,5), np.uint8)
            opening = cv2.morphologyEx(img_array, cv2.MORPH_OPEN, kernel)
            results['Morphologie'] = Image.fromarray(opening)
            
            # Détection de lignes Hough
            edges_for_lines = cv2.Canny(img_array, 50, 150)
            lines = cv2.HoughLines(edges_for_lines, 1, np.pi/180, threshold=60)
            line_img = np.zeros_like(img_array)
            if lines is not None:
                for line in lines[:5]:
                    rho, theta = line[0]
                    a = np.cos(theta)
                    b = np.sin(theta)
                    x0 = a * rho
                    y0 = b * rho
                    x1 = int(x0 + 1000 * (-b))
                    y1 = int(y0 + 1000 * (a))
                    x2 = int(x0 - 1000 * (-b))
                    y2 = int(y0 - 1000 * (a))
                    cv2.line(line_img, (x1,y1), (x2,y2), 255, 2)
            results['Hough Lines'] = Image.fromarray(line_img)
            
            # LBP simplifié
            lbp_img = np.zeros_like(img_array)
            rows, cols = img_array.shape
            for i in range(1, rows-1):
                for j in range(1, cols-1):
                    center = img_array[i, j]
                    code = 0
                    code |= (img_array[i-1, j-1] > center) << 7
                    code |= (img_array[i-1, j] > center) << 6
                    code |= (img_array[i-1, j+1] > center) << 5
                    code |= (img_array[i, j+1] > center) << 4
                    lbp_img[i, j] = code
            results['LBP Texture'] = Image.fromarray(lbp_img)
            
        elif block_number == 4:
            # Bloc 4: Analyse couleur spécialisée (256 filtres)
            img_color = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
            
            # Masque rouge (Pomme)
            lower_red1 = np.array([0, 50, 50])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 50, 50])
            upper_red2 = np.array([180, 255, 255])
            red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            red_mask = red_mask1 + red_mask2
            results['Masque Rouge'] = Image.fromarray(red_mask)
            
            # Masque vert (Concombre/Avocat)
            lower_green = np.array([40, 50, 50])
            upper_green = np.array([80, 255, 255])
            green_mask = cv2.inRange(hsv, lower_green, upper_green)
            results['Masque Vert'] = Image.fromarray(green_mask)
            
            # Masque jaune (Banane/Citron)
            lower_yellow = np.array([20, 50, 50])
            upper_yellow = np.array([40, 255, 255])
            yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
            results['Masque Jaune'] = Image.fromarray(yellow_mask)
            
            # Analyse de forme
            gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
            ret, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            shape_analysis = np.zeros_like(gray)
            for contour in contours:
                if cv2.contourArea(contour) > 50:
                    epsilon = 0.02 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    if len(approx) > 8:
                        cv2.drawContours(shape_analysis, [contour], -1, 255, -1)
                    elif len(approx) > 4:
                        cv2.drawContours(shape_analysis, [contour], -1, 128, -1)
            
            results['Analyse Forme'] = Image.fromarray(shape_analysis)
        
        return results
    
    def predict_with_model(self, image):
        """Faire une prédiction avec le modèle chargé"""
        if self.model is None:
            return self.simulate_prediction(image)
        
        try:
            processed_image = self.preprocess_image(image)
            predictions = self.model.predict(processed_image, verbose=0)
            
            results = {}
            for i, class_name in enumerate(self.classes):
                confidence = float(predictions[0][i] * 100)
                results[class_name] = round(confidence, 1)
            
            return results
        except Exception as e:
            st.error(f"Erreur lors de la prédiction: {e}")
            return self.simulate_prediction(image)
    
    def simulate_prediction(self, image):
        """Simuler une prédiction basée sur l'analyse des couleurs"""
        img_array = np.array(image)
        
        red_avg = np.mean(img_array[:, :, 0])
        green_avg = np.mean(img_array[:, :, 1])
        blue_avg = np.mean(img_array[:, :, 2])
        
        predictions = {"Pomme": 5, "Banane": 5, "Avocat": 5, "Concombre": 5, "Citron": 5}
        
        # Logique de simulation basée sur les couleurs dominantes
        if red_avg > green_avg and red_avg > blue_avg:
            predictions["Pomme"] = min(85, 60 + (red_avg - 120) / 3)
        elif green_avg > red_avg and green_avg > blue_avg:
            if green_avg > 140:
                predictions["Avocat"] = min(80, 50 + green_avg / 4)
            else:
                predictions["Concombre"] = min(80, 50 + green_avg / 5)
        elif red_avg > 120 and green_avg > 120 and blue_avg < 100:
            if red_avg > green_avg:
                predictions["Banane"] = min(85, 70 + (red_avg + green_avg - 240) / 3)
            else:
                predictions["Citron"] = min(80, 65 + (red_avg + green_avg - 240) / 3)
        
        # Ajouter du bruit réaliste
        for fruit in predictions:
            predictions[fruit] = max(1, predictions[fruit] + np.random.randint(-8, 12))
        
        # Normaliser
        total = sum(predictions.values())
        if total > 100:
            factor = 100 / total
            for fruit in predictions:
                predictions[fruit] = int(predictions[fruit] * factor)
        
        return predictions

def create_filter_grid(filter_results, title):
    """Grille compacte de vignettes (même style que les cartes réelles des blocs 1 et 2)."""
    st.markdown(f"**{title}**")

    if not filter_results:
        st.warning("Aucun filtre à afficher - uploadez une image pour voir les transformations")
        return

    tiles = "".join(
        f'<figure style="margin:0;text-align:center">'
        f'<img src="{cnn_viz.image_to_data_url(img)}" style="width:100%;aspect-ratio:1;object-fit:cover;'
        f'border-radius:6px;display:block;image-rendering:pixelated" alt="{name}">'
        f'<figcaption style="font-size:12px;color:#6b7280;margin-top:4px">{name}</figcaption></figure>'
        for name, img in filter_results.items())
    st.html(f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,160px));'
            f'gap:12px">{tiles}</div>')


REPO_ROOT = Path(__file__).resolve().parent.parent

# Exemples cliquables : images fruits-360 (fond blanc, comme à l'entraînement) et vraies photos de téléphone
EXAMPLES = [
    ("🍎", "Pomme", "data/raw/fruits-360/Test/Apple Red 1/321_100.jpg", False),
    ("🍌", "Banane", "data/raw/fruits-360/Test/Banana 1/100_100.jpg", False),
    ("🥑", "Avocat", "data/raw/fruits-360/Test/Avocado ripe 1/100_100.jpg", False),
    ("🥒", "Concombre", "data/raw/fruits-360/Test/Cucumber 3/r0_103_100.jpg", False),
    ("🍋", "Citron", "data/raw/fruits-360/Test/Lemon 1/321_100.jpg", False),
    ("🥑", "Avocat", "imagesexternes/IMG_0622.jpeg", True),
    ("🍌", "Banane", "imagesexternes/IMG_0623.jpeg", True),
    ("🍋", "Citron", "imagesexternes/IMG_0608.jpeg", True),
]

EXAMPLE_CSS = """
<style>
.st-key-exgrid [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:10px!important}
.st-key-exgrid [data-testid="stColumn"]{flex:1 1 calc(12.5% - 10px)!important;min-width:calc(12.5% - 10px)!important;width:auto!important}
@media (max-width:760px){.st-key-exgrid [data-testid="stColumn"]{flex:1 1 calc(25% - 10px)!important;min-width:calc(25% - 10px)!important}}
[class*="st-key-extile_"]{position:relative;background:#fff;border:2px solid #dfe9d6;border-radius:14px;
  padding:6px 6px 2px;gap:0!important;transition:transform .15s,border-color .15s,box-shadow .15s}
[class*="st-key-extile_"] div{position:static!important}
[class*="st-key-extile_"]:hover{border-color:#8fbf74;transform:translateY(-2px);box-shadow:0 6px 14px rgba(0,0,0,.08)}
[class*="st-key-extile_"]:has(.ex-on){border-color:#a16207;box-shadow:0 0 0 2px #a16207}
[class*="st-key-extile_"] .ex-wrap{display:block;line-height:0;margin:0 0 1rem}
[class*="st-key-extile_"] .ex-img{position:relative!important;display:block;width:100%;aspect-ratio:1;object-fit:cover;
  border-radius:9px;background:#f3f4f6}
[class*="st-key-extile_"] .ex-tag{position:absolute;right:10px;top:10px;font-size:13px;line-height:1;
  background:rgba(255,255,255,.9);border-radius:6px;padding:2px 3px}
[class*="st-key-extile_"] .ex-on{position:absolute;left:10px;top:10px;font:700 11px/1 sans-serif;color:#fff!important;
  background:#a16207;border-radius:6px;padding:3px 5px}
[class*="st-key-extile_"] button{background:transparent!important;border:none!important;box-shadow:none!important;
  min-height:0!important;padding:4px 0 2px!important;color:#284718!important;width:100%;min-width:0;overflow:hidden}
[class*="st-key-extile_"] button div{min-width:0;max-width:100%}
[class*="st-key-extile_"] button p{font-size:13px!important;font-weight:600;color:#284718!important;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis;max-width:100%}
[class*="st-key-extile_"] button::after{content:"";position:absolute;inset:0;border-radius:12px}
[class*="st-key-extile_"] button:focus-visible::after{box-shadow:0 0 0 3px #8fbf74}
@media (max-width:420px){[class*="st-key-extile_"] button p{font-size:11.5px!important;white-space:normal;
  line-height:1.15;text-align:center;word-break:normal!important;overflow-wrap:normal!important}}
@media (max-width:360px){[class*="st-key-extile_"] button p{font-size:10.5px!important}
  [class*="st-key-extile_"]{padding:4px 4px 1px}}
</style>
"""


@st.cache_data(show_spinner=False)
def example_thumbnail(path, size=160):
    """Vignette carrée légère d'un exemple (data URL)."""
    img = ImageOps.exif_transpose(Image.open(REPO_ROOT / path)).convert("RGB")
    return cnn_viz.image_to_data_url(ImageOps.fit(img, (size, size), Image.Resampling.LANCZOS))


def _pick_example(i):
    st.session_state.example_idx = i
    st.session_state.image_source = "example"
    st.session_state.upload_key = st.session_state.get("upload_key", 0) + 1   # vide le champ d'envoi


def _uploaded():
    key = f"upload_{st.session_state.get('upload_key', 0)}"
    st.session_state.image_source = "upload" if st.session_state.get(key) is not None else "example"


def choose_image():
    """Étape 1 : galerie d'exemples cliquables + envoi de sa propre photo. Retourne (image, libellé)."""
    st.session_state.setdefault("example_idx", 0)
    st.session_state.setdefault("image_source", "example")
    st.session_state.setdefault("upload_key", 0)
    from_upload = st.session_state.image_source == "upload"

    st.markdown("Toutes les étapes de la page se recalculent avec **l'image que vous choisissez ici**.")
    st.markdown("**① Cliquez sur un exemple**")
    st.markdown(EXAMPLE_CSS, unsafe_allow_html=True)
    with st.container(key="exgrid"):
        for i, (col, (emoji, name, path, phone)) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
            on = not from_upload and st.session_state.example_idx == i
            with col, st.container(key=f"extile_{i}"):
                st.markdown(f'<div class="ex-wrap"><img class="ex-img" src="{example_thumbnail(path)}" alt="{name}">'
                            + ('<span class="ex-tag" title="Photo de téléphone">📱</span>' if phone else "")
                            + ('<span class="ex-on">✓</span>' if on else "") + "</div>", unsafe_allow_html=True)
                st.button(f"{emoji} {name}".replace("Concombre", "Concom\u00adbre"), key=f"expick_{i}", on_click=_pick_example, args=(i,),
                          use_container_width=True)
    st.caption("Les 5 premiers viennent du jeu d'entraînement (fond blanc). Les 📱 sont de vraies photos de "
               "téléphone : plus difficiles, le réseau peut s'y tromper. Essayez le citron 📱 !")

    st.markdown("**② … ou utilisez votre propre photo**")
    uploaded = st.file_uploader(
        "📷 Sur téléphone, appuyez sur « Browse files » pour prendre une photo ; sur ordinateur, "
        "glissez une image ici. Formats : JPG, PNG, WEBP.",
        type=["jpg", "jpeg", "png", "webp"], key=f"upload_{st.session_state.upload_key}",
        on_change=_uploaded)
    st.caption("Conseil : un seul fruit, bien centré, sur un fond uni. Le réseau ne connaît que 5 fruits : "
               "🍎 pomme, 🍌 banane, 🥑 avocat, 🥒 concombre et 🍋 citron.")

    if from_upload and uploaded is not None:
        try:
            return ImageOps.exif_transpose(Image.open(uploaded)), "Votre image"
        except Exception:
            st.error("Impossible de lire cette image. Essayez un fichier JPG ou PNG.")
    emoji, name, path, phone = EXAMPLES[st.session_state.example_idx]
    return (ImageOps.exif_transpose(Image.open(REPO_ROOT / path)),
            f"Exemple : {emoji} {name}" + (" (photo 📱)" if phone else ""))


PREVIEW_WIDTH = 260


def show_input_preview(explorer, image, label):
    """Image d'origine + l'image 100×100 réellement donnée au modèle, à taille raisonnable."""
    model_view = Image.fromarray((explorer.preprocess_image(image)[0] * 255).astype(np.uint8))
    model_view = model_view.resize((PREVIEW_WIDTH, PREVIEW_WIDTH), Image.Resampling.NEAREST)
    col1, col2, col3 = st.columns([1, 1, 1.3])
    with col1:
        st.markdown(f"**{label}**")
        st.image(image, width=PREVIEW_WIDTH)
    with col2:
        st.markdown("**Ce que voit le modèle**")
        st.image(model_view, width=PREVIEW_WIDTH)
    with col3:
        st.markdown("**Pourquoi 100×100 ?**")
        st.write("Le modèle a été entraîné sur des images de **100×100 pixels**. Votre photo est donc "
                 "réduite à cette taille : les petits détails disparaissent, mais la forme et les couleurs "
                 "du fruit restent bien visibles. Chaque pixel devient 3 nombres (rouge, vert, bleu) entre 0 et 1.")


@st.fragment
def show_filter_zoom(explorer, current_image):
    """Section « Zoom sur un filtre » : seul ce fragment se relance quand on change de filtre."""
    if explorer.model is None or current_image is None:
        st.info("Le modèle n'est pas chargé : les filtres ne peuvent pas être affichés.")
        return
    model_input = explorer.preprocess_image(current_image)
    kernel, bias = explorer.model.get_layer("conv2d").get_weights()
    fmaps = cnn_viz.get_activations(explorer.model, model_input, ["conv2d"])["conv2d"]
    default = cnn_viz.pick_teaching_filter(model_input, fmaps) + 1

    st.markdown("**Les 32 filtres appris par le premier Conv2D**")
    st.caption("Chaque carré est un filtre 3×3 vu en couleur : clair = poids positifs, sombre = poids négatifs.")
    f = st.select_slider("Choisissez un filtre", options=list(range(1, 33)), value=default,
                         format_func=lambda n: f"n°{n}", key="filter_zoom_choice")
    st.html(cnn_viz.render_filter_gallery(kernel, f - 1))
    html, _ = cnn_viz.render_filter_zoom(model_input, kernel, bias, f - 1, fmaps[..., f - 1])
    st.html(html)
    st.caption("Les filtres des blocs suivants ont 32 à 256 canaux d'entrée au lieu de 3 couleurs : "
               "on ne peut plus les dessiner comme de petites images, mais ils fonctionnent exactement de la même façon.")


def show_block_visualisation(explorer, current_image, layers, render_fn, tab_labels):
    """Animation d'un bloc + onglets avec toutes les vraies cartes de chaque couche."""
    st.markdown("####  Visualisation du processus")
    if explorer.model is None or current_image is None:
        st.info("Le modèle n'est pas chargé : les cartes réelles ne peuvent pas être calculées.")
        return
    model_input = explorer.preprocess_image(current_image)
    acts = cnn_viz.get_activations(explorer.model, model_input, layers)
    st.html(render_fn(model_input, acts))

    st.markdown("**Les vraies cartes de caractéristiques de votre image**")
    st.caption("Chaque vignette montre ce qu'un filtre « voit » : jaune = forte réponse, violet = aucune. "
               "Certains filtres restent sombres : ils cherchent un motif absent de cette image.")
    shown = [l for l in layers if l in tab_labels]
    for tab, layer in zip(st.tabs([tab_labels[l] for l in shown]), shown):
        with tab:
            st.html(cnn_viz.render_feature_grid(acts[layer]))


def main():
    # Titre principal
    st.markdown("""
    <div class="title-container">
        <h1>EduFruit V3 - Explorateur de Réseau de Neurones</h1>
        <h3>Comprendre comment l'intelligence artificielle reconnaît les fruits</h3>
        <p><em>Une exploration interactive du fonctionnement interne d'un réseau de neurones convolutionnel</em></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialiser l'explorateur
    if 'explorer' not in st.session_state:
        st.session_state.explorer = EduFruitExplorer()
    
    explorer = st.session_state.explorer
    
    # Sidebar enrichie
    with st.sidebar:
        st.markdown("###  Paramètres & Informations")
        
        # Chargement du modèle
        st.markdown("####  Modèle")
        
        # Auto-chargement au premier démarrage - MODIFIÉ pour charger seulement les modèles "best"
        if 'model_auto_loaded' not in st.session_state:
            st.session_state.model_auto_loaded = True
            with st.spinner(" Recherche et chargement du dernier modèle 'best'..."):
                if explorer.auto_load_latest_best_model():
                    st.session_state.model_loaded = True
                    st.rerun()
        
        available_models = explorer.list_available_models()
        
        if available_models:
            # Compter les modèles "best"
            best_models_count = len([m for m in available_models if "best" in m.lower()])
            total_models_count = len(available_models)
            
            if best_models_count > 0:
                st.success(f" {best_models_count} modèle(s) 'best' trouvé(s) ({total_models_count} total)")
            else:
                st.info(f"📁 {total_models_count} modèle(s) trouvé(s) (aucun 'best')")
            
            selected_model = st.selectbox(
                "Choisir un modèle différent:",
                available_models,
                help="Les modèles 'best' sont affichés en premier, puis les autres par date"
            )
            
            model_path = str(explorer.models_dir / selected_model)
            
            if st.button(" Charger ce modèle"):
                with st.spinner("Chargement..."):
                    explorer.model = explorer.load_model(model_path)
                    if explorer.model:
                        st.session_state.model_loaded = True
                        st.rerun()
                        
        else:
            st.error("❌ Aucun modèle (.h5) trouvé dans le dossier models/")
            st.info(f"📁 Dossier recherché: {explorer.models_dir}")
        
        # Informations sur le modèle
        if explorer.model:
            total_params = explorer.model.count_params()
            st.info(f"**Paramètres:** {total_params:,}")
            st.info(f"**Classes:** {len(explorer.classes)}")
        else:
            st.markdown("#### En attente")
            st.info("Prédictions simulées activées")
        
        # Options d'affichage
        show_formulas = st.checkbox("Afficher les formules mathématiques", value=False)
        show_detailed_process = st.checkbox("Afficher le processus détaillé", value=False)
        
        st.markdown("---")

        st.markdown("""
              <div class="info-box">
                    <h4> Types de modèles</h4>
                       <ul>
                           <li><strong> "best"</strong> - Meilleure performance sur validation</li>
                           <li><strong> "final"</strong> - État final de l'entraînement</li>
                        </ul>
                 </div>
            """, unsafe_allow_html=True)
        with st.expander("ℹ️ Pourquoi deux modèles différents ?"):
             st.markdown("""
        **Modèle "best" (recommandé) :**
        - Sauvegardé automatiquement quand la performance est maximale
        - Peut provenir de l'époque 25, 30, ou n'importe quand durant l'entraînement
        - **Meilleure généralisation** sur de nouvelles images
        - Évite le surapprentissage tardif
        
        **Modèle "final" :**
        - Sauvegardé à la toute fin de l'entraînement (époque finale)
        - Peut avoir des performances légèrement inférieures
        - Utile pour l'analyse et la recherche
        - Archive complète du processus d'entraînement
        
        **💡 Conseil :** Utilisez toujours le modèle "best" pour les prédictions réelles !
        """)
             
        st.markdown("""
        <div class="warning-box">
            <h4> Détails Techniques</h4>
            <ul>
                <li><strong>Taille d'entrée:</strong> 100×100 pixels</li>
                <li><strong>4 blocs convolutionnels</strong></li>
                <li><strong>Filtres:</strong> 32→64→128→256</li>
                <li><strong>Régularisation:</strong> Dropout, BatchNorm</li>
                <li><strong>Classification:</strong> 5 classes de fruits</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)     
        # Informations éducatives (déplacées de la colonne droite)
        st.markdown("""
        <div class="info-box">
            <h4> Comment ça marche?</h4>
            <p>Un réseau de neurones convolutionnel (CNN) analyse l'image étape par étape:</p>
            <ol>
                <li><strong>Détection des bords</strong> - Contours du fruit</li>
                <li><strong>Textures</strong> - Peau lisse/rugueuse</li>
                <li><strong>Formes</strong> - Rond, allongé, etc.</li>
                <li><strong>Couleurs</strong> - Rouge, jaune, vert</li>
                <li><strong>Classification</strong> - Décision finale</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        
        # Conseils d'utilisation
        st.markdown("""
        <div class="success-box">
            <h4> Conseils pour de meilleurs résultats</h4>
            <ul>
                <li><strong>Image claire</strong> - Bonne résolution</li>
                <li><strong>Fruit centré</strong> - Bien visible</li>
                <li><strong>Fond neutre</strong> - Pas de distractions</li>
                <li><strong>Éclairage uniforme</strong> - Éviter les ombres</li>
                <li><strong>Un seul fruit</strong> - Pas de mélanges</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Fruits supportés
        st.markdown("""
        <div class="info-box">
            <h4> Fruits supportés par EduFruit V3</h4>
            <ul>
                <li>🍎 <strong>Pommes</strong> - Toutes variétés</li>
                <li>🍌 <strong>Bananes</strong> - Mûres ou vertes</li>
                <li>🥑 <strong>Avocats</strong> - Différents stades</li>
                <li>🥒 <strong>Concombres</strong> - Formes diverses</li>
                <li>🍋 <strong>Citrons</strong> - Meyer et classiques</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Contenu principal - Une seule colonne
    # Étape 1: Upload d'image
    with st.expander("**Étape 1 - Choisir une image de fruit**", expanded=True):
        current_image, label = choose_image()
        show_input_preview(explorer, current_image, label)

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Prétraitement:</strong><br>
            • Redimensionnement: Image → 100×100 pixels<br>
            • Normalisation: Pixel(0-255) → Pixel(0-1)<br>
            • Formule: pixel_normalisé = pixel_original ÷ 255
            </div>
            """, unsafe_allow_html=True)
    
    # Zoom : un filtre et ce qu'il fait à l'image
    with st.expander("**Zoom sur un filtre - que fait-il à votre image ?**", expanded=True):
        st.write("Avant d'entrer dans les blocs, regardons de près **un seul filtre** : ce qu'il contient, "
                 "comment il parcourt l'image, et le calcul exact qu'il fait à chaque position.")
        show_filter_zoom(explorer, current_image)

    # Étape 2: Bloc Convolutionnel 1
    with st.expander("**Bloc 1 - Détection des contours de base (32 filtres)**", expanded=True):
        st.write("Le réseau commence par détecter les formes de base comme les bords et les contours du fruit. Cette première couche convolutionnelle détecte les caractéristiques simples : bords, lignes, contours. C'est comme si le réseau apprenait à \"voir\" les formes basiques de votre fruit.")
        
        st.write("Le réseau commence par analyser l'image avec **deux couches convolutionnelles successives** utilisant 32 filtres chacune.")
        st.write("""
**Ce que détecte ce bloc :**
- **Détection de contours** : Trouve où l'objet commence et finit
- **Invariance spatiale** : Peut détecter un contour n'importe où dans l'image
""")
        if show_detailed_process:
            st.write("""
**Processus détaillé :**
- **1ère Conv2D(32)** : Détecte les bords horizontaux, verticaux et diagonaux
- **BatchNormalization** : Stabilise l'apprentissage et accélère la convergence  
- **2ème Conv2D(32)** : Affine la détection des contours et combine les caractéristiques
- **MaxPooling2D(2×2)** : Réduit la taille de 100×100 → ~48×48 tout en gardant l'essentiel
- **Dropout(25%)** : Prévient le surapprentissage en désactivant aléatoirement des neurones
""")

        
        st.write("**Résultat :** Le bloc transforme l'image RGB en 32 cartes de caractéristiques qui \"voient\" les contours du fruit.")
        
        show_block_visualisation(explorer, current_image, cnn_viz.BLOCK1_LAYERS, cnn_viz.render_block1, {
            "conv2d": "Conv2D n°1 · 98×98", "batch_normalization": "Après BatchNorm",
            "conv2d_1": "Conv2D n°2 · 96×96", "max_pooling2d": "MaxPooling · 48×48"})

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Convolution 2D:</strong><br>
            S(i,j) = ΣΣ I(i+m,j+n) × K(m,n)<br>
            <strong>Dimensions:</strong> 100×100×3 → Conv 98×98×32 → Conv 96×96×32 → MaxPool 48×48×32
            </div>
            """, unsafe_allow_html=True)

    # Étape 3: Bloc Convolutionnel 2
    with st.expander("**Bloc 2 - Textures et Motifs (64 filtres)**", expanded=True):
        st.write("Le réseau détecte maintenant les textures de la peau du fruit et les motifs répétitifs.")
        
        st.write("Le deuxième bloc se concentre sur l'analyse des **textures et motifs complexes** avec 64 filtres pour capturer plus de nuances que le bloc précédent.")
        
        if show_detailed_process:
            st.write("""
**Architecture du Bloc 2 :**
- **1ère Conv2D(64, 3×3)** : Détecte les micro-textures de la peau des fruits
- **BatchNormalization** : Stabilise l'apprentissage avec plus de filtres actifs
- **2ème Conv2D(64, 3×3)** : Combine les textures en motifs plus sophistiqués
- **MaxPooling2D(2×2)** : Réduit la résolution de ~48×48 → ~22×22
- **Dropout(25%)** : Évite la spécialisation excessive sur des textures spécifiques
""")
        
        st.write("""
**Ce que détecte ce bloc :**
- **Peau lisse** d'une pomme vs **surface rugueuse** d'un avocat
- **Motifs striés** d'une banane vs **texture granuleuse** d'une orange
- **Variations de brillance** et micro-détails de surface
- **Patterns répétitifs** caractéristiques de chaque type de fruit

**Transformation :** L'image passe de 32 → 64 cartes de caractéristiques, doublant la capacité d'analyse des textures tout en réduisant la taille spatiale pour se concentrer sur l'essentiel.
""")
        
        show_block_visualisation(explorer, current_image, cnn_viz.BLOCK2_LAYERS, cnn_viz.render_block2, {
            "conv2d_2": "Conv2D n°1 · 46×46", "batch_normalization_1": "Après BatchNorm",
            "conv2d_3": "Conv2D n°2 · 44×44", "max_pooling2d_1": "MaxPooling · 22×22"})

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Convolution sur 32 cartes:</strong><br>
            S(i,j,f) = ReLU( Σ<sub>c=1..32</sub> ΣΣ I(i+m,j+n,c) × K<sub>f</sub>(m,n,c) + b<sub>f</sub> )<br>
            <strong>Dimensions:</strong> 48×48×32 → Conv 46×46×64 → Conv 44×44×64 → MaxPool 22×22×64<br>
            <strong>Champ récepteur:</strong> 6×6 → 16×16 pixels de l'image d'origine
            </div>
            """, unsafe_allow_html=True)

    # Étape 4: Bloc Convolutionnel 3
    with st.expander("**Bloc 3 - Formes Complexes (128 filtres)**", expanded=True):
        st.write("Reconnaissance de formes plus complexes et spécifiques à chaque type de fruit.")
        
        st.write("Le troisième bloc se concentre sur la **reconnaissance de formes géométriques** avec 128 filtres pour une analyse encore plus fine des caractéristiques structurelles.")
        
        if show_detailed_process:
            st.write("""
**Architecture du Bloc 3 :**
- **1ère Conv2D(128, 3×3)** : Identifie les formes globales et leurs contours
- **BatchNormalization** : Maintient la stabilité avec 128 filtres simultanés
- **2ème Conv2D(128, 3×3)** : Affine la détection des formes et capture leurs variations
- **MaxPooling2D(2×2)** : Compresse de ~22×22 → ~9×9 en préservant la géométrie
- **Dropout(25%)** : Prévient la mémorisation de formes spécifiques
""")
        
        st.write("""
**Ce que détecte ce bloc :**
- **Forme ronde** d'une pomme vs **forme allongée** d'une banane
- **Silhouette ovale** d'un avocat vs **forme sphérique** d'une orange
- **Courbures caractéristiques** et angles spécifiques à chaque fruit
- **Proportions géométriques** : rapport largeur/hauteur distinctif
- **Symétries** et **asymétries** naturelles des fruits
- **Contours globaux** qui définissent la signature visuelle de chaque espèce

**Transformation :** L'image évolue de 64 → 128 cartes de caractéristiques, doublant la capacité d'analyse des formes tout en se concentrant sur les aspects géométriques essentiels.
""")
        
        show_block_visualisation(explorer, current_image, cnn_viz.BLOCK3_LAYERS, cnn_viz.render_block3, {
            "conv2d_4": "Conv2D n°1 · 20×20", "batch_normalization_2": "Après BatchNorm",
            "conv2d_5": "Conv2D n°2 · 18×18", "max_pooling2d_2": "MaxPooling · 9×9"})

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Convolution sur 64 cartes:</strong><br>
            S(i,j,f) = ReLU( Σ<sub>c=1..64</sub> ΣΣ I(i+m,j+n,c) × K<sub>f</sub>(m,n,c) + b<sub>f</sub> )<br>
            <strong>Dimensions:</strong> 22×22×64 → Conv 20×20×128 → Conv 18×18×128 → MaxPool 9×9×128<br>
            <strong>Champ récepteur:</strong> 16×16 → 36×36 pixels de l'image d'origine
            </div>
            """, unsafe_allow_html=True)

    # Étape 5: Bloc Convolutionnel 4
    with st.expander("**Bloc 4 - Caractéristiques Spécialisées (256 filtres)**", expanded=True):
        st.write("Détection des caractéristiques très spécifiques qui permettent de distinguer chaque fruit.")
        
        st.write("Le dernier bloc est le plus **spécialisé** : 256 filtres, une seule convolution et **pas de MaxPooling**. Ses cartes, déjà très petites, sont envoyées telles quelles à la Moyenne Globale.")
        
        if show_detailed_process:
            st.write("""
**Architecture du Bloc 4 :**
- **Conv2D(256, 3×3)** : UNE SEULE convolution avec 256 filtres ultra-spécialisés
- **BatchNormalization** : Stabilise les 256 activations simultanées
- **Dropout(25%)** : Régularisation finale avant la classification
- **AUCUN MaxPooling** : les cartes ne font déjà plus que 7×7 (9×9 → 7×7 à cause de la convolution) ; un pooling de plus les réduirait à 3×3 et effacerait l'emplacement des parties du fruit
""")
        
        st.write("""
**Ce que détecte ce bloc :** chaque case voit maintenant la moitié de la photo, donc les filtres combinent **forme, couleur et texture** à la fois. Par exemple :
- **Banane** : une forme allongée et courbée, jaune (ou verte si elle n'est pas mûre)
- **Pomme** : une forme ronde à la couleur unie, rouge, verte ou jaune, souvent avec une queue
- **Avocat** : une forme de poire et une peau sombre et granuleuse
- **Concombre** : un long cylindre vert foncé
- **Citron** : un ovale jaune aux extrémités pointues

Ces combinaisons servent à séparer les fruits qui se ressemblent : la **banane et le citron** sont tous deux jaunes mais n'ont pas la même forme ; la **pomme verte et l'avocat** ont des couleurs proches mais pas la même texture.

*Personne n'a programmé ces détecteurs : le réseau les a appris seul pendant l'entraînement. Les exemples ci-dessus sont des interprétations de ce qu'ils captent.*

**Transformation :** 128 → 256 cartes de 7×7, les plus spécialisées du réseau.
""")
        
        show_block_visualisation(explorer, current_image, cnn_viz.BLOCK4_LAYERS, cnn_viz.render_block4, {
            "conv2d_6": "Conv2D · 7×7", "batch_normalization_3": "Après BatchNorm"})

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Convolution sur 128 cartes:</strong><br>
            S(i,j,f) = ReLU( Σ<sub>c=1..128</sub> ΣΣ I(i+m,j+n,c) × K<sub>f</sub>(m,n,c) + b<sub>f</sub> )<br>
            <strong>Dimensions:</strong> 9×9×128 → Conv 7×7×256 (pas de MaxPooling)<br>
            <strong>Champ récepteur:</strong> 36×36 → 52×52 pixels de l'image d'origine
            </div>
            """, unsafe_allow_html=True)

    # Étape 6: Global Average Pooling
    with st.expander("**Étape 6 - Moyenne Globale**", expanded=True):
        st.write(" À cette étape, nous avons 256 cartes de caractéristiques de 7×7 pixels chacune.\n\n Le Global Average Pooling calcule la **valeur moyenne** de chaque carte : il additionne tous les pixels d'une carte (49 valeurs) puis divise par 49. Cette opération transforme nos 256 cartes en exactement **256 valeurs numériques** - une par caractéristique détectée.\n\n  Peu importe où se trouve une caractéristique dans l'image, sa 'force moyenne' sera capturée de la même façon. Ces 256 nombres résument parfaitement toute l'information nécessaire pour identifier le fruit !")
        
        st.write("""
**Transformation cruciale :** Les 256 cartes de caractéristiques de 7×7 pixels (soit 12,544 valeurs) sont compressées en exactement **256 valeurs numériques**.

**Comment ça fonctionne :**
- Pour chaque carte de 7×7 = 49 pixels, calcule la **moyenne arithmétique**
- Résultat : 49 valeurs → 1 seule valeur représentative
- Répète l'opération pour les 256 cartes
- **Avantage :** Peu importe où se trouve la caractéristique dans l'image, sa 'force moyenne' est capturée

**Résultat :** 256 nombres qui résument TOUTE l'information visuelle nécessaire pour identifier le fruit.
""")
        
        st.markdown("####  Visualisation du processus")
        if explorer.model is not None and current_image is not None:
            model_input = explorer.preprocess_image(current_image)
            gap_acts = cnn_viz.get_activations(explorer.model, model_input, cnn_viz.GAP_LAYERS)
            st.html(cnn_viz.render_gap(gap_acts))

            gap_values = gap_acts["global_average_pooling2d"]
            top5 = set(np.argsort(gap_values)[::-1][:5])
            colors = ["#a16207" if i in top5 else ("#8fbf74" if v >= 0 else "#c4b5fd")
                      for i, v in enumerate(gap_values)]
            fig_gap = go.Figure(go.Bar(
                x=list(range(1, len(gap_values) + 1)), y=gap_values, marker_color=colors,
                hovertemplate="Carte n°%{x}<br>Moyenne : %{y:.3f}<extra></extra>"))
            fig_gap.update_layout(
                title="Les 256 vraies valeurs de la Moyenne Globale pour votre image",
                xaxis_title="Carte (caractéristique)", yaxis_title="Moyenne",
                height=360, margin=dict(l=10, r=10, t=50, b=10), bargap=0.1,
                plot_bgcolor="white", paper_bgcolor="white")
            fig_gap.add_hline(y=0, line_color="#6b7280", line_width=1)
            st.plotly_chart(fig_gap, use_container_width=True)
            st.caption("Survolez une barre pour voir le numéro de la carte et sa moyenne. "
                       "En doré : les 5 caractéristiques les plus présentes dans votre image.")
        else:
            st.info("Le modèle n'est pas chargé : les valeurs réelles ne peuvent pas être calculées.")

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Global Average Pooling :</strong><br>
            GAP<sub>f</sub> = (1/49) × Σ<sub>i=1..7</sub> Σ<sub>j=1..7</sub> carte<sub>f</sub>[i,j]<br>
            <strong>Résultat:</strong> 7×7×256 → 256 valeurs (aucun poids à apprendre)
            </div>
            """, unsafe_allow_html=True)

    # Étape 7: Classification finale
    with st.expander("**Étape 7 - Classification Finale**", expanded=True):
        st.write("Le réseau transforme les 256 valeurs en probabilités pour chaque type de fruit.")
        
        st.write("La classification utilise **trois couches denses successives** pour transformer les 256 caractéristiques extraites en décision finale ultra-précise.")
        
        if show_detailed_process:
            st.write("""
**Architecture de classification :**

**1. Dense Layer 1 (256 → 512 neurones) :**
- **Expansion :** Multiplie les possibilités de combinaisons par 2
- **ReLU + BatchNorm + Dropout(50%)** : Apprentissage robuste et régularisé

**2. Dense Layer 2 (512 → 256 neurones) :**  
- **Consolidation :** Affine et optimise les combinaisons importantes
- **ReLU + BatchNorm + Dropout(50%)** : Évite le surapprentissage

**3. Dense Layer 3 (256 → 5 classes) :**
- **Décision finale :** Transforme en probabilités via Softmax
- **Sortie :** 5 probabilités qui somment à 100%
""")
        
        st.write("""
**Ce que traite cette étape :**
- **Combinaisons complexes** : "Rouge + rond + lisse" = forte probabilité de pomme
- **Associations multi-caractéristiques** : "Jaune + allongé + strié" = signature banane
- **Exclusions logiques** : Si "long et vert foncé" alors probabilité faible pour citron
- **Pondérations intelligentes** : Importance relative des couleurs vs formes selon le contexte
- **Résolution d'ambiguïtés** : Distinguer une pomme verte d'un avocat par la texture, une banane d'un citron par la forme
- **Calibrage des certitudes** : Ajuster les probabilités selon la clarté des signaux
- **Décision multicritères** : Synthèse finale de tous les indices visuels collectés
- **Gestion des cas limites** : Fruits partiellement visibles ou en transition de maturité

**Transformation :** Les 256 caractéristiques abstraites deviennent 5 probabilités concrètes permettant l'identification précise du fruit.
""")
        
        st.markdown("####  Visualisation du processus")
        if explorer.model is not None and current_image is not None:
            model_input = explorer.preprocess_image(current_image)
            cls_acts = cnn_viz.get_activations(explorer.model, model_input, cnn_viz.CLASSIFIER_LAYERS)
            cls_weights = {n: explorer.model.get_layer(n).get_weights() for n in ("dense", "dense_1", "dense_2")}
            st.html(cnn_viz.render_classifier(cls_acts, cls_weights, explorer.classes, explorer.class_emojis))

        # Prédictions avec nouveau layout
        if current_image:
            predictions = explorer.predict_with_model(current_image)
            
            col_prob, col_pred = st.columns([2, 1])  # 2/3 pour probas, 1/3 pour prédiction
            
            with col_prob:
                # Graphique des probabilités (plus large)
                prob_df = pd.DataFrame({
                    'Fruit': [f"{name}" for name in explorer.classes],  # Sans emojis dans le graphique
                    'Probabilité': [predictions[name] for name in explorer.classes]
                })
                
                fig_prob = px.bar(
                    prob_df,
                    x='Probabilité',
                    y='Fruit',
                    orientation='h',
                    title="Probabilités pour chaque fruit",
                    color='Probabilité',
                    color_continuous_scale='Blues'
                )
                fig_prob.update_layout(height=350, showlegend=False)
                fig_prob.update_traces(texttemplate='%{x:.1f}%', textposition='outside')
                st.plotly_chart(fig_prob, use_container_width=True)
            
            with col_pred:
                # Prédiction finale (plus compact)
                best_fruit = max(predictions, key=predictions.get)
                best_confidence = predictions[best_fruit]
                fruit_emoji = explorer.class_emojis[explorer.classes.index(best_fruit)]
                
                st.markdown(f"""
                <div class="prediction-result-compact">
                    <h3> Résultat</h3>
                    <div class="fruit-prediction">
                        <span class="fruit-emoji">{fruit_emoji}</span>
                        <span class="fruit-name">{best_fruit}</span>
                    </div>
                    <div class="confidence-score">{best_confidence:.1f}%</div>
                    <div class="confidence-label">de confiance</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Uploadez une image pour voir la prédiction finale")

        if show_formulas:
            st.markdown("""
            <div class="formula-box">
            <strong>Couche dense:</strong> y = ReLU(W·x + b) &nbsp;(256 → 512 → 256)<br>
            <strong>Fonction Softmax:</strong> P(fruit<sub>i</sub>) = e<sup>score<sub>i</sub></sup> ÷ Σ<sub>j</sub> e<sup>score<sub>j</sub></sup><br>
            <strong>Résultat:</strong> 5 probabilités qui font 100 % au total
            </div>
            """, unsafe_allow_html=True)
    
        

    # Architecture complète : tout le parcours de l'image, avec ses vrais tenseurs
    with st.expander("**Architecture complète - tout le parcours de votre image**", expanded=True):
        if explorer.model is not None and current_image is not None:
            model_input = explorer.preprocess_image(current_image)
            arch_acts = cnn_viz.get_activations(explorer.model, model_input, cnn_viz.ARCH_LAYERS)
            st.html(cnn_viz.render_architecture(explorer.model, model_input, arch_acts,
                                                explorer.classes, explorer.class_emojis))
        else:
            st.info("Chargez un modèle et choisissez une image pour voir tout le parcours.")


if __name__ == "__main__":
    main()