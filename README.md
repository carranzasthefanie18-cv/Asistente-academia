# Asistente Academia Militar - Academia Esparta

Proyecto de analítica predictiva e inteligencia artificial generativa para evaluar y orientar a postulantes de la Academia Militar.

## Componentes del Proyecto
* **Dataset:** `Dataset_Academia_Militar.csv` (500 registros de postulantes con horas de estudio, simulacros y rendimiento físico).
* **Modelo de Clasificación:** Predice si el postulante ingresa o no (`Resultado_Postulacion`).
* **Modelo de Regresión:** Estima el puntaje final proyectado (`Puntaje_Final_Simulacro`).
* **Agente Generativo:** `Asistente-Acadmia-Esparta` implementado en **Azure AI Foundry** (`proyecto-final1603535`) con el modelo **GPT-4o** (`Agente_azure.py`).
* **Interfaz Web:** Aplicación desarrollada en Python con **Flask** que integra las predicciones de Machine Learning con las recomendaciones personalizadas del agente.
