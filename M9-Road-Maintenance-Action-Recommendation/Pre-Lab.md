# Pre-Lab

## Setting Up Your IBM Quantum Account

This lab sends a quantum circuit to a real IBM quantum computer, so you need an IBM Quantum Platform account before starting the lab. Follow the setup module here:

[**M0: IBM Quantum Setup**](../M0-Getting-Started-Overview-and-Hello-World-Example/IBM-Quantum-Setup.md)

By the end of setup, you should have:

- Your IBM Quantum**Account**

- Your IBM Quantum **API key**
- Your instance **CRN**
- Both saved in Google Colab Secrets (key icon in the left sidebar) as IBM_QUANTUM_TOKEN and IBM_QUANTUM_CRN

## Lab Details

You will predict whether a road segment needs maintenance using three kinds of models, then run the quantum model on actual IBM hardware and compare it with the simulator.

1. **Explore the data.** Load the ESC 12 pavement dataset (over 1 million road segments) and look at its condition, traffic, and environmental features.
2. **Select features.** Use forward sequential feature selection to pick the 4 most useful features. Four features means four qubits, since each feature is encoded on one qubit.
3. **Preprocess.** Scale features to the range [0, π] so they work as qubit rotation angles, and build a balanced 800-sample training set and 1,000-sample test set.
4. **Train three models (in simulation, with PennyLane):**
   - **Classical:** Gaussian Naive Bayes, trained on both the full dataset and the 800-sample subset
   - **Hybrid:** a quantum kernel fed into a classical SVM
   - **Fully quantum:** a Variational Quantum Classifier (VQC)
5. **Run on real hardware (with Qiskit).** Rebuild the trained VQC in Qiskit, confirm it matches the PennyLane predictions, then transpile it for an IBM quantum processor and submit the 1,000 test points as a single job (about 4–5 QPU minutes).
6. **Compare.** Benchmark all five results (classical subset, classical full, hybrid, VQC simulator, VQC hardware) on the same test set.

**Why train on the simulator but test on hardware?** Training a VQC on real hardware would take roughly 92,000 circuit runs for the 100 training steps used here, which isn’t practical.

## Why This Dataset Matters

Transportation agencies have far more road segments than they have maintenance budget. Indicators like the Pavement Condition Index (PCI), International Roughness Index (IRI), and rut depth, combined with traffic load (AADT) and rainfall, are what engineers use to decide which segments to repair first. A model that flags segments needing maintenance supports preventive repair before failures get increasingly more expensive.

## Learning Objectives

**By the end of this module, you will be able to:**

1. Describe pavement condition assessment and the role of surface distress indicators and environmental features in predicting road maintenance needs.
2. Explain the importance of comparing classical and quantum machine learning approaches for real-world infrastructure classification tasks.
3. Apply the knowledge learned in this module to analyze, classify, and benchmark road maintenance predictions using classical, hybrid, and fully quantum machine learning models.
4. Explain how classical data are encoded into qubit states (angle embedding and entangling gates) and how a variational quantum classifier and a quantum kernel use those states to make predictions.
5. Execute a trained quantum classifier on real IBM Quantum hardware and evaluate how hardware noise (gate errors and finite measurement shots) changes its predictions compared with a noiseless simulator.
6. Adapt the module's code to a new tabular dataset by changing the data source, target, and feature set, and interpret how dataset characteristics (size, class balance, feature separability) affect the relative performance of classical, hybrid, and quantum models.

---
*Source: <https://sites.google.com/view/qml4se/m9-road-maintenance-action-recommendation/pre-lab>*
