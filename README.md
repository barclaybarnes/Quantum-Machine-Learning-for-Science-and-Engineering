# QML4S&E: Quantum Machine Learning Cybertraining for Science and Engineering

<p align="center">
  <a href="https://SITE-LINK-PLACEHOLDER">
    <img src="https://img.shields.io/badge/%F0%9F%8C%90%20Visit%20the%20QML4S%26E%20Website-Start%20Here-1f6feb?style=for-the-badge" alt="Visit the QML4S&E Website">
  </a>
</p>

> **📍 Start here: [QML4S&E Website](https://SITE-LINK-PLACEHOLDER)**
> The website is the main home of the learning modules. This repository mirrors the module materials (pre-lab, notebook, post-lab) for version control and open-source access.

---

## About

The purpose of this project is to host cybertraining materials for Quantum Machine Learning technology. The goal of this cybertraining is to prepare the scientific and engineering research workforce with advanced Quantum Machine Learning technology development knowledge and skills.

More and more data science research for science and engineering (S&E) is facing the big challenge of analyzing extremely large and fast-growing data. Quantum Machine Learning (QML) applies Quantum Computing (QC) and Quantum Information (QI) to Machine Learning (ML) to address the problems of low precision prediction and long processing time for large scale and complex datasets that traditional ML algorithms face. It has become one of the main streams for Quantum Information Science and Engineering (QISE) applications. There is a high demand to develop a workforce in QML for S&E that can explore, apply, and develop quantum advanced Cyberinfrastructure (CI) tools for S&E research projects. However, QML is underrepresented in most schools' computing curricula, and there is also a need for hands-on, adoptable QML learning materials and faculty with expertise in QML.

### Project Goals

1. Train and empower S&E researchers with QML knowledge and skills for data analysis and enhance their real-world research capability with advanced CI.
2. Build diverse and interdisciplinary communities of collaborative research support in QML for S&E.

We pursue these goals through:

- Developing innovative, portable, hands-on labware integrated into multiple courses and curricula
- Enhancing and engaging student learning with active learning approaches
- Broadening dissemination of QML learning through an online repository and a browser-based development environment

---

## How the Modules Work

Every module follows a three-stage hands-on learning cycle:

| Stage | Purpose | File |
|---|---|---|
| **Pre-Lab** | Conceptualization: background concepts and lab overview | `PreLab.md` |
| **Lab** | Hands-on practice in Google Colab | `*.ipynb` |
| **Post-Lab** | Creative enhancement: extension questions and analysis | `PostLab.md` |

All notebooks run in **Google Colab**, so you only need a web browser. There's nothing to install locally. Modules are open-source, self-contained, and designed to be adapted for your own courses.

---

## Modules

| # | Module | Folder | Open in Colab |
|---|---|---|---|
| M0 | Overview, Hello World Example, and IBM Quantum Account Setup | [`M0_HelloWorld/`](M0_HelloWorld/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M0_HelloWorld/NOTEBOOK.ipynb) |
| M1 | Quantum Support Vector Machine | [`M1_QSVM/`](M1_QSVM/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M1_QSVM/NOTEBOOK.ipynb) |
| M2 | Quantum Neural Networks | [`M2_QNN/`](M2_QNN/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M2_QNN/NOTEBOOK.ipynb) |
| M3 | Quantum vs. Classical Machine Learning | [`M3_QML_vs_ML/`](M3_QML_vs_ML/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M3_QML_vs_ML/NOTEBOOK.ipynb) |
| M4 | QML in Predicting Product Backorder | [`M4_Backorder/`](M4_Backorder/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M4_Backorder/NOTEBOOK.ipynb) |
| M5 | QML in Quality Prediction and Inspection | [`M5_QualityPrediction/`](M5_QualityPrediction/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M5_QualityPrediction/NOTEBOOK.ipynb) |
| M6 | QML in Patient Flow Analysis | [`M6_PatientFlow/`](M6_PatientFlow/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M6_PatientFlow/NOTEBOOK.ipynb) |
| M7 | QML in Energy Consumption Estimation | [`M7_EnergyConsumption/`](M7_EnergyConsumption/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M7_EnergyConsumption/NOTEBOOK.ipynb) |
| M8 | QML in Maintenance Recommendation | [`M8_HardwareMaintenance/`](M8_HardwareMaintenance/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M8_HardwareMaintenance/M8_HardwareMaintenance.ipynb) |
| M9 | Road Maintenance Prediction (runs on real IBM quantum hardware) | [`M9_RoadMaintenance/`](M9_RoadMaintenance/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ORG/REPO/blob/main/M9_RoadMaintenance/M9_RoadMaintenance.ipynb) |

> Module content and numbering are subject to change. The [website](https://SITE-LINK-PLACEHOLDER) always has the current list.

---

## Repository Structure

```
.
├── README.md
├── M0_HelloWorld/
│   ├── PreLab.md
│   ├── <notebook>.ipynb
│   └── PostLab.md
├── M1_QSVM/
│   ├── PreLab.md
│   ├── <notebook>.ipynb
│   └── PostLab.md
├── ...
└── M9_RoadMaintenance/
    ├── PreLab.md
    ├── M9_RoadMaintenance.ipynb
    └── PostLab.md
```

---

## Getting Started

1. Pick a module from the table above (new to QML? start with **M0**).
2. Read the module's `PreLab.md`.
3. Click **Open in Colab** to launch the notebook in your browser, then run the cells top to bottom.
   - Some notebooks load datasets from Google Drive. Update the file path in the notebook if prompted.
   - Modules that run on real quantum hardware need a free [IBM Quantum](https://quantum.cloud.ibm.com/) account. Store your API key and instance CRN in Colab Secrets (key icon in the left sidebar), not in the notebook itself.
4. Finish with the module's `PostLab.md`.

---

## Contributing

This repository is part of the QML4S&E community effort to promote long-term QML research for S&E. Issues and pull requests are welcome, whether that's bug fixes, dataset suggestions, or new modules.

---

## Acknowledgments

The work is partially supported by the U.S. National Science Foundation under award \#2413540. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the National Science Foundation.

Developed at Kennesaw State University, College of Computing and Software Engineering.

## License

<!-- TODO: choose a license (e.g., MIT for code, CC BY 4.0 for lab text) and add a LICENSE file -->
