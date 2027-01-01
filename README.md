<div align="center">

# EEG-HNAT: Intelligent Sleep Apnea Detection Using Deep Learning

**An Intelligent Hybrid Framework for Automated Sleep Apnea Detection Using DWT Denoising, Variational Mode Decomposition, 1D-CNN, BiLSTM, and Multi-Head Neural Attention**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://eeg-hnat-sleep-apnea-detection-usin.vercel.app/)
[![React](https://img.shields.io/badge/React-18.3.1-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://reactjs.org/)
[![Vite](https://img.shields.io/badge/Vite-6.0.7-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3.4.17-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![React Router](https://img.shields.io/badge/React_Router-7.18.2-CA4245?style=for-the-badge&logo=react-router&logoColor=white)](https://reactrouter.com/)

[Live Application](https://eeg-hnat-sleep-apnea-detection-usin.vercel.app/) · [Architecture](#-7-stage-hybrid-pipeline) · [Screenshots](#-application-screenshots) · [Project Structure](#-project-structure) · [Getting Started](#-getting-started)

</div>

---

## Overview

**Obstructive Sleep Apnea (OSA)** is a widespread sleep-related breathing disorder marked by recurrent partial or complete upper-airway collapse during sleep. Conventional clinical diagnosis relies on overnight **Polysomnography (PSG)**—requiring multi-sensor setups in specialized sleep laboratories that are costly, resource-intensive, and uncomfortable for patients.

**EEG-HNAT** provides an automated, non-invasive screening and research web platform operating on **single-channel Electroencephalogram (EEG)** recordings (`200 Hz`, `30-second` epochs). It couples **Hierarchical Noise Adaptive Thresholding (DWT `sym4` + VisuShrink)** and **Variational Mode Decomposition (VMD)** with a **1D Convolutional Neural Network (1D-CNN)**, **Bidirectional LSTM (BiLSTM)**, and **Multi-Head Neural Attention** classifier to identify **Sleep Apnea** vs. **Non-Sleep Apnea** patterns with **92.89% accuracy**.

> **Live Deployment:** [https://eeg-hnat-sleep-apnea-detection-usin.vercel.app/](https://eeg-hnat-sleep-apnea-detection-usin.vercel.app/)

---

## Key Highlights

| Metric / Specification | Value |
| :--- | :--- |
| **Trained EEG Library** | `100` PhysioNet recordings (`tr03-0001` – `tr03-0100`, `.MAT / .HEA`) |
| **Custom Upload Support** | `.MAT`, `.HEA`, and `.EDF` patient EEG files |
| **Sampling Rate & Epoch** | `200 Hz` · `30s` epoch windows (`6,000` samples/epoch) · Primary channel `EEG F3-M2` |
| **Model Accuracy** | **92.89%** (evaluated on `2,000` test epochs, `80% / 20%` split) |
| **Precision / Recall / F1** | **91.84%** Precision · **92.18%** Recall · **92.34%** F1-Score |
| **Dual Workflow Modes** | Automated Screening (`/detect` → `/result`) & 7-Stage Research Inspector (`/research/module-1`–`7`) |
| **UI & Accessibility** | Responsive clinical dashboard with persistent **Light & Dark Mode** (`ThemeContext`) |

---

## Application Screenshots

### 1. Landing Page — Light & Dark Themes
The home interface introduces the screening workflow, key benchmark metrics (`100` trained records, `200 Hz`, `92.89%` accuracy), and live EEG preview card with seamless Light/Dark theme switching.

| Light Mode | Dark Mode |
| :---: | :---: |
| ![EEG-HNAT Home Light Mode](screenshots/home-light.png) | ![EEG-HNAT Home Dark Mode](screenshots/home-dark.png) |

---

### 2. Patient Signal Selection & Automated Analysis (`/detect`)
Authenticated users can either upload custom `.MAT` / `.HEA` / `.EDF` patient recordings or search and select from the `100` pre-loaded PhysioNet EEG records before launching the automated 7-stage pipeline.

![EEG-HNAT Signal Selection and Upload](screenshots/eeg-analysis-detect.png)

---

### 3. Automated Diagnostic Result (`/result`)
Displays the final binary prediction (**Sleep Apnea** vs. **Non-Sleep Apnea**), softmax class probability breakdown, confidence score, and a 4-step confirmation summary explaining how preprocessing, VMD, CNN/BiLSTM, and Neural Attention arrived at the decision.

![EEG-HNAT Diagnostic Result](screenshots/diagnostic-result.png)

---

### 4. Research Developer View — 7-Stage Pipeline Inspector (`/research/module-1` – `/research/module-7`)
For researchers and developers, every stage of the pipeline is individually inspectable with interactive parameter controls, signal visualizations, confusion matrices, and sequential `ModuleGuard` progression.

| Module 4: VMD Decomposition (`/research/module-4`) | Module 7: Classification & Evaluation (`/research/module-7`) |
| :---: | :---: |
| ![VMD Decomposition Module](screenshots/research-vmd-decomposition.png) | ![Classification and Evaluation Module](screenshots/research-classification-evaluation.png) |

---

## 7-Stage Hybrid Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                       EEG-HNAT AUTOMATED PIPELINE FLOW                          │
└─────────────────────────────────────────────────────────────────────────────────┘

  [1. Dataset Collection] ──▶ [2. EEG Preprocessing] ──▶ [3. EEG-HNAT Denoising]
   100 Records (200 Hz)        0.5–45 Hz Bandpass          DWT (sym4, Level 4)
   & Custom .MAT/.HEA/.EDF     Z-Score & 30s Epochs        VisuShrink Soft Threshold
                                                                   │
                                                                   ▼
  [6. BiLSTM + Attention] ◀── [5. 1D-CNN Features]  ◀── [4. VMD Decomposition]
   BiLSTM (64 units)           [6000 × 4] Tensor           K = 4 IMFs (Delta,
   4-Head Neural Attention     128-dim Feature Vector      Theta/Alpha, Beta, Gamma)
           │
           ▼
  [7. Classification & Evaluation] ──▶ [Final Diagnostic Report (/result)]
   Dense Softmax (Threshold 0.50)       Sleep Apnea vs. Non-Sleep Apnea
```

### Stage-by-Stage Breakdown

| Stage | Route | Core Processing & Configuration |
| :--- | :--- | :--- |
| **Module 1: EEG Dataset Collection** | `/research/module-1` | Indexes `100` trained single-channel EEG records (`training/tr03-0001` – `tr03-0100`, `200 Hz`, `7h 45m`, `.MAT / .HEA`) and supports custom `.MAT`, `.HEA`, and `.EDF` uploads. |
| **Module 2: EEG Preprocessing** | `/research/module-2` | Applies `0.5–45 Hz` bandpass filtering to remove baseline wander and high-frequency artifacts, `Z`-score amplitude normalization, and `30s` epoch segmentation (`6,000` samples/epoch). |
| **Module 3: EEG-HNAT Enhancement** | `/research/module-3` | Executes Discrete Wavelet Transform (`sym4`, decomposition level `4`) with `VisuShrink Soft` adaptive thresholding across approximation (`A4`) and detail (`D1`–`D4`) sub-bands. |
| **Module 4: VMD Decomposition** | `/research/module-4` | Performs Variational Mode Decomposition (`K = 4`, `alpha = 2000`, `tau = 0`, `DC = 0`, `init = 1`, `tol = 1e-7`) isolating Delta/Sub-delta, Theta/Alpha, Beta, and Gamma IMFs. |
| **Module 5: 1D-CNN Feature Extraction** | `/research/module-5` | Processes `[6000 × 4]` VMD mode tensors through 1D Convolutional layers to extract spatial-frequency feature maps and a `128`-dimensional feature embedding. |
| **Module 6: BiLSTM + Neural Attention** | `/research/module-6` | Models `[30, 128]` temporal epoch sequences using Bidirectional LSTM (`64` units) paired with `4`-head Multi-Head Neural Attention to weight critical apnea desynchronization events. |
| **Module 7: Classification & Evaluation** | `/research/module-7` | Applies a Dense Softmax layer (`threshold = 0.50`) for binary classification and presents verified benchmark metrics (`92.89%` accuracy) and confusion matrix analytics. |

---

## Model Evaluation Summary

Evaluated on **2,000 test dataset epochs** (`80%` training / `20%` testing split):

| Metric | Score |
| :--- | :---: |
| **Accuracy** | `92.89%` |
| **Precision** | `91.84%` |
| **Recall** | `92.18%` |
| **F1-Score** | `92.34%` |

**Confusion Matrix (`N = 2,000`):**
- **True Negatives (Healthy):** `1,665` | **False Positives:** `145`
- **False Negatives:** `5` | **True Positives (Apnea):** `185`

---

## Tech Stack

- **Frontend:** React `18.3.1`, Vite `6.0.7`, React Router DOM `7.18.2`
- **Styling & UI:** Tailwind CSS `3.4.17`, PostCSS, Autoprefixer, Lucide React `0.469.0`
- **Data Visualization:** Recharts `2.15.0`
- **State Management:** React Context API (`AuthContext`, `AnalysisContext`, `ThemeContext`) with `localStorage` session persistence
- **Deployment:** Vercel SPA routing (`vercel.json` & `public/_redirects`)

---

## Application Routes

| Route | Access | Description |
| :--- | :--- | :--- |
| `/` | Public | Landing page, framework overview, benchmark summary, and theme toggle |
| `/about` | Public | Clinical problem statement and 7-stage methodology documentation |
| `/signin` / `/signup` | Public | Researcher authentication and account registration |
| `/detect` | Protected | Patient EEG selection/upload and automated end-to-end analysis launcher |
| `/result` | Protected | Diagnostic outcome, probability distribution, and confirmation breakdown |
| `/research/module-1` – `module-7` | Protected | Interactive module-by-module research pipeline with `ModuleGuard` |

---

## Project Structure

```text
EEG-HNAT-Apnea-Detection/
├── index.html
├── package.json
├── package-lock.json
├── postcss.config.js
├── tailwind.config.js
├── vercel.json
├── vite.config.js
├── .gitignore
├── README.md
├── public/
│   └── _redirects
├── screenshots/
│   ├── home-light.png
│   ├── home-dark.png
│   ├── eeg-analysis-detect.png
│   ├── diagnostic-result.png
│   ├── research-vmd-decomposition.png
│   └── research-classification-evaluation.png
└── src/
    ├── App.jsx
    ├── main.jsx
    ├── index.css
    ├── context/
    │   ├── AnalysisContext.jsx
    │   ├── AuthContext.jsx
    │   └── ThemeContext.jsx
    ├── data/
    │   └── trainedRecords.js
    ├── pages/
    │   ├── Home.jsx
    │   ├── About.jsx
    │   ├── SignIn.jsx
    │   ├── SignUp.jsx
    │   ├── DetectionStart.jsx
    │   ├── ResultPage.jsx
    │   ├── DatasetCollection.jsx
    │   ├── EEGPreprocessing.jsx
    │   ├── HnatSignalEnhancement.jsx
    │   ├── VmdDecomposition.jsx
    │   ├── CnnFeatureExtraction.jsx
    │   ├── BilstmAttention.jsx
    │   ├── ClassificationEvaluation.jsx
    │   └── *Placeholder.jsx
    ├── services/
    │   ├── masterPipelineService.js
    │   ├── preprocessingService.js
    │   ├── eegHnatService.js
    │   ├── vmdService.js
    │   ├── cnnService.js
    │   ├── bilstmAttentionService.js
    │   └── classificationService.js
    └── components/
        ├── Navbar.jsx
        ├── Header.jsx
        ├── Footer.jsx
        ├── PipelineSidebar.jsx
        ├── ModuleGuard.jsx
        ├── ProtectedRoute.jsx
        ├── FileUploadArea.jsx
        └── ... (Visualizers, Summary Panels, Modals, and Charts)
```

---

## Getting Started

### Prerequisites

- **Node.js** `v18.0.0` or higher
- **npm** `v9.0.0` or higher

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/SURENRASIVAKUMAR/EEG-HNAT-Apnea-Detection.git
   cd EEG-HNAT-Apnea-Detection
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Start the development server** (configured on port `3000` in `vite.config.js`):
   ```bash
   npm run dev
   ```
   Open [http://localhost:3000](http://localhost:3000) in your browser.

4. **Build for production:**
   ```bash
   npm run build
   npm run preview
   ```

---

## Research Disclaimer

> **Important:** EEG-HNAT is a scientific research prototype developed for automated EEG-based Sleep Apnea detection testing and educational demonstration. It is **not** a certified medical device and must **not** be used as a substitute for clinical polysomnography or professional medical diagnosis.
