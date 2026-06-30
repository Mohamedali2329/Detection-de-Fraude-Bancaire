# ============================================================
#  DETECTION DE FRAUDE BANCAIRE — Mohamed Ali Abed
#  Dataset : Credit Card Fraud Detection (Kaggle)
#  Modèles  : XGBoost + Random Forest + SMOTE
# ============================================================

# ─────────────────────────────────────────────────────────────
# ETAPE 0 : INSTALLATION (à exécuter dans Google Colab)
# ─────────────────────────────────────────────────────────────
# !pip install xgboost imbalanced-learn scikit-learn pandas matplotlib seaborn


# ─────────────────────────────────────────────────────────────
# ETAPE 1 : IMPORTS
# ─────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings('ignore')

print("✅ Tous les imports sont OK !")


# ─────────────────────────────────────────────────────────────
# ETAPE 2 : CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────────
# Télécharge le fichier depuis Kaggle :
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# puis upload-le dans Colab ou place-le dans le même dossier

df = pd.read_csv('creditcard.csv')

print("\n📊 APERÇU DU DATASET :")
print(f"  Nombre de transactions : {len(df):,}")
print(f"  Nombre de colonnes     : {df.shape[1]}")
print(f"\n  Transactions normales  : {(df['Class'] == 0).sum():,} ({(df['Class']==0).mean()*100:.2f}%)")
print(f"  Transactions fraudeuses: {(df['Class'] == 1).sum():,} ({(df['Class']==1).mean()*100:.2f}%)")

# Explication :
# V1 à V28 = features anonymisées (PCA appliquée par la banque pour confidentialité)
# Amount    = montant de la transaction
# Time      = secondes écoulées depuis la première transaction
# Class     = 0 (normal) ou 1 (fraude)  <-- notre cible


# ─────────────────────────────────────────────────────────────
# ETAPE 3 : VISUALISATION DU DÉSÉQUILIBRE
# ─────────────────────────────────────────────────────────────
plt.figure(figsize=(6, 4))
counts = df['Class'].value_counts()
bars = plt.bar(['Normal (0)', 'Fraude (1)'],
               counts.values,
               color=['#2196F3', '#E94560'],
               edgecolor='black')

for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1000,
             f'{val:,}',
             ha='center', fontweight='bold')

plt.title('Distribution des classes — Forte asymétrie !', fontsize=13)
plt.ylabel('Nombre de transactions')
plt.tight_layout()
plt.savefig('distribution_classes.png', dpi=150)
plt.show()
print("📈 Graphique sauvegardé : distribution_classes.png")


# ─────────────────────────────────────────────────────────────
# ETAPE 4 : PRÉPARATION DES DONNÉES
# ─────────────────────────────────────────────────────────────

# 4.1 — Normalisation de Amount et Time
# (les autres features V1-V28 sont déjà normalisées via PCA)
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])

# 4.2 — Séparation features / cible
X = df.drop(columns=['Class', 'Amount', 'Time'])
y = df['Class']

print(f"\n✅ Features utilisées : {X.shape[1]} colonnes")
print(f"   X shape : {X.shape}")
print(f"   y shape : {y.shape}")

# 4.3 — Split train / test (80% / 20%)
# Stratify=y pour garder le même ratio fraude/normal dans les deux sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # IMPORTANT : garder la proportion de fraudes
)

print(f"\n📂 Split train/test :")
print(f"   Train : {len(X_train):,} transactions")
print(f"   Test  : {len(X_test):,} transactions")
print(f"   Fraudes dans le test : {y_test.sum()}")


# ─────────────────────────────────────────────────────────────
# ETAPE 5 : APPLICATION DE SMOTE
# ─────────────────────────────────────────────────────────────
# SMOTE = Synthetic Minority Over-sampling Technique
# Il génère de nouvelles fraudes SYNTHÉTIQUES (pas des copies, 
# mais des interpolations entre fraudes existantes)
# On l'applique UNIQUEMENT sur le train, JAMAIS sur le test !

print("\n⚙️  Application de SMOTE sur le train...")
print(f"   Avant SMOTE : {y_train.value_counts()[0]:,} normaux | {y_train.value_counts()[1]:,} fraudes")

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"   Après SMOTE : {(y_train_resampled==0).sum():,} normaux | {(y_train_resampled==1).sum():,} fraudes")
print("✅ Dataset équilibré !")


# ─────────────────────────────────────────────────────────────
# ETAPE 6 : ENTRAÎNEMENT DES MODÈLES
# ─────────────────────────────────────────────────────────────

# --- MODÈLE 1 : Random Forest ---
print("\n🌲 Entraînement Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,    # 100 arbres de décision
    max_depth=10,        # profondeur max de chaque arbre
    random_state=42,
    n_jobs=-1            # utilise tous les CPU disponibles
)
rf_model.fit(X_train_resampled, y_train_resampled)
print("✅ Random Forest entraîné !")

# --- MODÈLE 2 : XGBoost ---
print("\n⚡ Entraînement XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=100,    # 100 boosting rounds
    max_depth=6,         # profondeur max des arbres
    learning_rate=0.1,   # pas d'apprentissage
    scale_pos_weight=1,  # déjà équilibré avec SMOTE
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
xgb_model.fit(X_train_resampled, y_train_resampled)
print("✅ XGBoost entraîné !")


# ─────────────────────────────────────────────────────────────
# ETAPE 7 : ÉVALUATION DES MODÈLES
# ─────────────────────────────────────────────────────────────

def evaluer_modele(nom, modele, X_test, y_test):
    """
    Fonction qui évalue un modèle et affiche toutes les métriques
    """
    print(f"\n{'='*55}")
    print(f"  📊 RÉSULTATS : {nom}")
    print(f"{'='*55}")

    # Prédictions
    y_pred      = modele.predict(X_test)
    y_pred_proba = modele.predict_proba(X_test)[:, 1]

    # Calcul des métriques
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred)
    auc       = roc_auc_score(y_test, y_pred_proba)

    print(f"  Precision  : {precision:.4f}  → fraudes détectées correctement")
    print(f"  Recall     : {recall:.4f}  → fraudes réelles retrouvées")
    print(f"  F1-Score   : {f1:.4f}  → équilibre precision/recall")
    print(f"  AUC-ROC    : {auc:.4f}  → pouvoir discriminant global")

    print(f"\n  Rapport détaillé :")
    print(classification_report(y_test, y_pred,
                                target_names=['Normal', 'Fraude']))

    return y_pred, y_pred_proba, {'precision': precision,
                                   'recall': recall,
                                   'f1': f1,
                                   'auc': auc}


rf_pred,  rf_proba,  rf_scores  = evaluer_modele("Random Forest", rf_model,  X_test, y_test)
xgb_pred, xgb_proba, xgb_scores = evaluer_modele("XGBoost",       xgb_model, X_test, y_test)


# ─────────────────────────────────────────────────────────────
# ETAPE 8 : VISUALISATIONS
# ─────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- 8.1 Matrices de confusion ---
for ax, pred, nom, color in zip(
    [axes[0], axes[1]],
    [rf_pred, xgb_pred],
    ['Random Forest', 'XGBoost'],
    ['Blues', 'Reds']
):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap=color,
                xticklabels=['Normal', 'Fraude'],
                yticklabels=['Normal', 'Fraude'], ax=ax)
    ax.set_title(f'Matrice de confusion\n{nom}', fontsize=12)
    ax.set_ylabel('Réel')
    ax.set_xlabel('Prédit')

# --- 8.2 Courbes ROC ---
for proba, nom, color in zip(
    [rf_proba, xgb_proba],
    ['Random Forest', 'XGBoost'],
    ['#2196F3', '#E94560']
):
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    axes[2].plot(fpr, tpr, label=f'{nom} (AUC={auc:.3f})', color=color, lw=2)

axes[2].plot([0,1], [0,1], 'k--', label='Aléatoire (AUC=0.500)')
axes[2].set_xlabel('Taux de Faux Positifs (FPR)')
axes[2].set_ylabel('Taux de Vrais Positifs (TPR)')
axes[2].set_title('Courbes ROC — Comparaison des modèles')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('resultats_modeles.png', dpi=150)
plt.show()
print("📈 Graphique sauvegardé : resultats_modeles.png")


# ─────────────────────────────────────────────────────────────
# ETAPE 9 : FEATURE IMPORTANCE (XGBoost)
# ─────────────────────────────────────────────────────────────
print("\n🔍 Top 10 features les plus importantes (XGBoost) :")

importances = pd.Series(
    xgb_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#E94560', edgecolor='black')
plt.title('Top 10 Features Importantes — XGBoost', fontsize=13)
plt.xlabel('Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()
print(importances)
print("📈 Graphique sauvegardé : feature_importance.png")


# ─────────────────────────────────────────────────────────────
# ETAPE 10 : COMPARAISON FINALE
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  🏆 COMPARAISON FINALE DES MODÈLES")
print("="*55)

comparaison = pd.DataFrame({
    'Métrique'      : ['Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
    'Random Forest' : [rf_scores['precision'],  rf_scores['recall'],
                       rf_scores['f1'],          rf_scores['auc']],
    'XGBoost'       : [xgb_scores['precision'], xgb_scores['recall'],
                       xgb_scores['f1'],         xgb_scores['auc']],
})

print(comparaison.to_string(index=False))

meilleur = 'XGBoost' if xgb_scores['f1'] > rf_scores['f1'] else 'Random Forest'
print(f"\n  🥇 Meilleur modèle (F1-Score) : {meilleur}")
print("="*55)

print("""
╔══════════════════════════════════════════════════╗
║  Projet terminé ! Prochaines étapes :            ║
║  1. Publie ce notebook sur Kaggle ou GitHub      ║
║  2. Ajoute le lien dans ton CV                   ║
║  3. Essaie d'optimiser avec GridSearchCV         ║
╚══════════════════════════════════════════════════╝
""")
