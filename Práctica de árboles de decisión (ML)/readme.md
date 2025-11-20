# Clasificación del Wine Dataset con Árboles de Decisión

Este repositorio contiene la implementación en Python de un clasificador de Árbol de Decisión aplicado al **Wine Dataset** de scikit-learn, siguiendo las instrucciones de la práctica.

## 1. Opiniones de los Resultados y Análisis de max_depth

### Precisión Obtenida

| Modelo | Parámetro `max_depth` | Precisión en Datos de Prueba |
| :---: | :---: | :---: |
| **Modelo 1** | `2` (Limitada) | **0.9444** |
| **Modelo 2** | `None` (Profundidad Completa) | **0.9722** |

### Análisis de Reglas y Profundidad

* **Modelo con `max_depth=2` (Reglas Interpretables):**
    * **Reglas:** Son **simples, cortas y altamente interpretables**. Por ejemplo: *Si `proline` es menor a X, y `flavanoids` es menor a Y, clasifica como Clase 0*.
    * **Observación:** Logra una alta precisión (94.44%) con muy pocas reglas, lo que es excelente para **explicar** por qué se clasificó un vino de cierta manera.

* **Modelo con `max_depth=None` (Profundidad Completa):**
    * **Reglas:** Son **numerosas, largas y muy específicas**, creando múltiples condiciones anidadas.
    * **Observación:** La precisión mejora marginalmente a **0.9722**, pero el árbol se vuelve **complejo y propenso al sobreajuste (overfitting)**. El clasificador es menos útil para la "programación lógica" porque las reglas pierden valor de interpretación humana. Se **confirma** la relación: **Más profundidad = Mayor Precisión (generalmente) y Menor Interpretación**.

## 2. Requerimientos para una Base de Conocimiento Propia

### ¿Cree que su base de conocimiento cumple con los requerimientos?

**Mi respuesta es: SÍ.**

### Justificación

Un Árbol de Decisión es un modelo de **Clasificación Supervisada** que requiere datos estructurados con:

1.  **Características (Features):** Columnas con valores numéricos o categóricos.
2.  **Clase (Target):** Una columna de etiquetas categóricas (ej. 0, 1, 2, 'Aprobó', 'Reprobó').

Si mi base de conocimiento propia (por ejemplo, datos de estudiantes o empleados) sigue este formato tabular, **cumple con los requisitos básicos** para entrenar un árbol.

### De ser mi respuesta SÍ: Características y Clases

**Base de Conocimiento Propia: Datos de Rendimiento Académico**

| Tipo de Variable | Característica (Input) | Clase (Output) |
| :---: | :---: | :---: |
| **Numérica** | Horas de Estudio Semanales | **Rendimiento** (Clase 0: Bajo, Clase 1: Medio, Clase 2: Alto) |
| **Numérica** | Promedio de Asistencia | **Estado Final** (Clase 0: Reprobó, Clase 1: Aprobó) |
| **Categórica** | Tipo de Estudio (Presencial/Online) | |

### De ser mi respuesta NO (Escenario Hipotético)

Si la base de conocimiento fueran datos no estructurados (ej. una colección de ensayos de estudiantes sin notas asociadas):

* **Cambios Necesarios:** Se requeriría aplicar técnicas de **Procesamiento de Lenguaje Natural (PLN)** para **vectorizar** o extraer características numéricas del texto (ej. longitud del ensayo, recuento de errores gramaticales). Además, se necesitaría **etiquetar manualmente** el rendimiento (Clase A, B, C) de cada ensayo.

* **Uso del Método de Regresión:** El método de Regresión se usaría si el objetivo fuera predecir un **valor continuo**, no una categoría. Por ejemplo, si en lugar de clasificar el vino en Tipo 1, 2 o 3, quisiéramos predecir el **Precio de Mercado** (un número) basándonos en sus características químicas.