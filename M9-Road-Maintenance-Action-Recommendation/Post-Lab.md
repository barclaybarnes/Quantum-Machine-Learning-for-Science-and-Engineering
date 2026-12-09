# Post-Lab

*With our traditional Gaussian Naive Bayes, Hybrid Quantum Kernel SVM, and Variational Quantum Classifier (VQC) models tested on the road maintenance dataset, and the trained VQC run on a real IBM quantum computer, it's time to consider ways to enhance the Quantum and Hybrid Quantum Machine Learning models for even better performance on real-world datasets.*

*Please answer the following questions:*

- *What types of datasets are suitable for Hybrid and Quantum Machine Learning?*
- *What adjustments can improve the performance of Hybrid and Quantum Machine Learning?*
- *How closely did the hardware predictions match the simulator? Which hardware noise sources (two-qubit gate error, readout error, finite shots) are most likely responsible for any difference?*
- *Why does each feature need its own qubit in this lab, and how does that limit the number of features we can use?*
- *Why is the VQC trained on the simulator and only run on real hardware for inference?*

*Try the following and compare the results with the original run:*

- *Change the number of quantum training samples (`N_QUANTUM` = 200, 400, 800, 1200) and plot accuracy against training time.*
- *Swap the ansatz for a different PennyLane template (for example `BasicEntanglerLayers` or `SimplifiedTwoDesign`), or try a different optimizer (`AdamOptimizer`, `GradientDescentOptimizer`).*
- *Rerun the hardware job with `resilience_level=1` (readout error mitigation) and compare accuracy and QPU time against the raw run.*
- *Try a different tabular dataset (change `CSV_PATH`, `TARGET`, and `CANDIDATE_FEATURES`) and compare the performance of the traditional Naive Bayes, Hybrid Quantum Kernel SVM, and VQC models.*
