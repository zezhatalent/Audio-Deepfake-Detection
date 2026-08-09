# Audio Deepfake Detection System

## Location: d:/Final Year Project for 2026+ batchs/Audio-Deepfake-Detection/

## Description:
This project implements an AI system to detect voice cloning and deepfake audio using acoustic analysis and machine learning.

## Key Features:
- Distinguishes genuine human speech from AI-generated voice clones
- Robust to real-world audio degradation (phone call compression, background noise)
- Real-time or near-real-time analysis mode suitable for call center verification workflows
- Benchmark detection accuracy across multiple voice-cloning tools/generators

## Literature Survey Pointers:
- The ASVspoof challenge series is the standard academic benchmark for audio spoofing/deepfake detection
- Voice-cloning artifacts (unnatural pitch micro-variation, spectral smoothing) can be detected using features like CQCC combined with CNN/ResNet classifiers
- Most 'deepfake detection' student projects focus on video; audio-only voice-clone detection for financial fraud is rare

## Proposed System / Methodology:
Train a CNN/ResNet-based classifier on ASVspoof dataset using CQCC/spectrogram features to distinguish genuine vs synthetic speech. Augment training data with simulated phone-call degradations (codec compression, band-limiting, added noise) for real-world robustness. Build a simple call-analysis demo where incoming audio is streamed through the detector in near-real-time, flagging a risk score if voice-cloning artifacts are detected, simulating integration into a bank's call-verification workflow. Test generalization by evaluating against voice samples from cloning tools not seen during training.

## Module-wise Breakdown:
1. Module 1 - Dataset Preparation: ASVspoof synthetic spectrograms for genuine vs fake speech with class-specific patterns
2. Module 2 - Classifier Training: CNN/ResNet model trained on synthetic spectrograms to distinguish genuine vs fake speech
3. Module 3 - Robustness Augmentation: Simulate phone-call degradations (codec compression, noise, band-limiting) in training data
4. Module 4 - Near-Real-Time Analysis Pipeline: Rolling window analysis producing continuously updated risk score
5. Module 5 - Call-Center Demo Interface: UI simulating bank call-verification dashboard showing live risk score during calls
6. Module 6 - Generalization Testing: Evaluate detector against voice samples from cloning tools not in training set

## Technology Stack:
Python, PyTorch/TensorFlow (CNN models), librosa (audio feature extraction), ASVspoof public dataset, audio augmentation libraries, Streamlit/React for demo dashboard

## Hardware / Special Requirements:
None required — runs on standard laptop; GPU (Colab free tier) speeds up training but is optional

## Expected Outcome:
A working demo where genuine voice samples pass as authentic while AI-cloned versions are correctly flagged as synthetic in near-real-time, with measured accuracy retained under phone-call-like audio degradation and against unseen cloning tools.

## Files to Create:
- README.md
- requirements.txt
- setup.bat
- start.bat
- .gitignore
- tools/generate_report.py
- docs/Project_Report.docx
- docs/figures/
- app/
  - models.py
  - feature_extractor.py
  - classifier.py
  - augmentation.py
  - realtime_pipeline.py
  - synthetic_data.py
- server/
  - main.py
- frontend/
  - package.json
  - vite.config.js
  - index.html
  - src/
    - main.jsx
    - App.jsx
    - RiskPanel.jsx
    - AudioWaveform.jsx
    - RiskScoreDisplay.jsx
    - SpeechSynthesis.jsx
  - styles.css
- data/
  - synthetic_audio/
  - test_cases/
- tools/
  - generate_report.py

Write ALL files. Run the report generator. Don't use real audio files.