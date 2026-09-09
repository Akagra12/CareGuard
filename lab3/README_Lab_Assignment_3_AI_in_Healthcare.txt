# Lab Assignment – 3: AI in Healthcare

## Course Information
- **Course:** B.Tech
- **Course Type:** Specialization Elective
- **Course Code:** CSET343
- **Course Name:** AI in Healthcare
- **Year:** 4th Year
- **Semester:** VII

## 1. Objective
This lab covers data acquisition, cleaning, preprocessing, and analysis of four medical data modalities: tabular, textual, image, and signal data.

It also covers healthcare-specific concerns including invalid clinical values, missingness, PHI/privacy, image metadata, class imbalance, and signal noise.

## 2. Datasets

| Part | Data Type | Dataset | File Format |
|---|---|---|---|
| A | Tabular | Pima Indians Diabetes Dataset | CSV |
| B | Textual | MTSamples Medical Transcriptions | CSV |
| C | Image | Chest X-Ray (Pneumonia) Dataset | ZIP/images |
| D | Signal | MIT-BIH Arrhythmia Database (ECG) | DAT/HEA/ATR or ZIP |

## 3. Part A – Tabular Data
**Dataset:** Pima Indians Diabetes Dataset

Tasks:
- Load and inspect the dataset
- Check missing/invalid values
- Handle clinically implausible zero values
- Perform EDA and visualizations
- Perform hypothesis testing
- Perform Chi-square test
- Perform ANOVA
- Feature engineering
- Feature selection
- Feature scaling
- Prepare model-ready data

## 4. Part B – Textual Data
**Dataset:** MTSamples Medical Transcriptions

Typical columns:
- `description`
- `medical_specialty`
- `sample_name`
- `transcription`
- `keywords`

Tasks:
- Load and inspect the CSV
- Check missing values and duplicates
- Use `transcription` as the main text column
- Clean medical text
- Consider masking possible PHI/PII
- Analyze specialties and text length
- Perform text EDA
- Tokenization
- TF-IDF feature extraction
- Prepare model-ready text features

## 5. Part C – Image Data
**Dataset:** Chest X-Ray (Pneumonia)

Typical classes:
- `NORMAL`
- `PNEUMONIA`

Tasks:
- Load and inspect images
- Count images by class
- Visualize sample images
- Resize images
- Normalize pixel values
- Create image tensors
- Feature extraction
- Image augmentation
- Discuss class imbalance
- Consider imaging metadata/privacy

If the full dataset is too large for Colab upload, a small balanced sample can be used for the lab demonstration, for example 20 NORMAL + 20 PNEUMONIA images.

**Do not convert X-ray images to CSV.**

## 6. Part D – Signal Data
**Dataset:** MIT-BIH Arrhythmia Database (ECG)

Tasks:
- Load ECG records
- Inspect signal information
- Plot ECG waveforms
- Apply noise removal/filtering
- Create signal windows
- Perform signal EDA
- Extract signal features
- Demonstrate signal augmentation
- Prepare model-ready signal windows/features

Keep related ECG files together, for example:
```text
100.dat
100.hea
100.atr
```

## 7. General Workflow
```text
Data Acquisition
      ↓
Inspection
      ↓
Cleaning
      ↓
Missing/Invalid Value Handling
      ↓
Privacy / PHI Consideration
      ↓
EDA
      ↓
Feature Engineering
      ↓
Feature Selection / Extraction
      ↓
Noise Removal
      ↓
Augmentation
      ↓
Preprocessing
      ↓
Model-Ready Data
```

## 8. Google Colab
1. Open Google Colab.
2. Upload/open the lab notebook.
3. Run cells from top to bottom.
4. Upload A and B as CSV files.
5. Upload C as images or a ZIP containing image folders.
6. Keep the related D ECG files together.
7. Check all outputs and plots.
8. Save the completed notebook.

Suggested notebook name:
```text
Lab_Assignment_3_AI_in_Healthcare_Akagra_Gangwar.ipynb
```

## 9. Submission Checklist
- [ ] Part A completed
- [ ] Part B completed
- [ ] Part C completed
- [ ] Part D completed
- [ ] Cleaning demonstrated
- [ ] EDA demonstrated
- [ ] Hypothesis test completed
- [ ] Chi-square test completed
- [ ] ANOVA completed
- [ ] Feature engineering/selection/extraction demonstrated
- [ ] Noise removal demonstrated where relevant
- [ ] Augmentation demonstrated where relevant
- [ ] Plots and outputs visible
- [ ] Notebook saved
