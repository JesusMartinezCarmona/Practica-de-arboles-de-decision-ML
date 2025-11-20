import numpy as np
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split

wine = load_wine()
X = wine.data
y = wine.target


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("Tamaño del conjunto de entrenamiento (80%):", X_train.shape[0])
print("Tamaño del conjunto de prueba (20%):", X_test.shape[0])
print("-" * 50)

tree_depth_2 = DecisionTreeClassifier(max_depth=2, random_state=42)
tree_depth_2.fit(X_train, y_train)

precision_depth_2 = tree_depth_2.score(X_test, y_test)
print(f"Precisión en datos de prueba (max_depth=2): {precision_depth_2:.4f}\n")

rules_depth_2 = export_text(
    tree_depth_2, 
    feature_names=wine.feature_names, 
    class_names=wine.target_names
)
print("--- Reglas del Árbol de Decisión (max_depth=2) ---")
print(rules_depth_2)
print("-" * 50)


tree_full_depth = DecisionTreeClassifier(max_depth=None, random_state=42)
tree_full_depth.fit(X_train, y_train)

precision_full_depth = tree_full_depth.score(X_test, y_test)
print(f"Precisión en datos de prueba (max_depth=None): {precision_full_depth:.4f}\n")


rules_full_depth = export_text(
    tree_full_depth, 
    feature_names=wine.feature_names, 
    class_names=wine.target_names
)
print("--- Fragmento de Reglas del Árbol (max_depth=None) ---")
print(rules_full_depth[:400] + "\n...(El árbol completo es mucho más largo y complejo)")
print("-" * 50)

# --- CONCLUSIÓN DE ACTIVIDADES ---
print("Notas sobre el cambio de max_depth:")
print(f"1. Precisiones:")
print(f"   - max_depth=2: {precision_depth_2:.4f}")
print(f"   - max_depth=None: {precision_full_depth:.4f}")
print(f"2. Reglas:")
print(f"   - max_depth=2: Las reglas son cortas y fáciles de interpretar.")
print(f"   - max_depth=None: Las reglas son largas, muy específicas y difíciles de interpretar, indicando mayor complejidad y riesgo de sobreajuste.")