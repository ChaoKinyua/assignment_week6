# 🌍 EDGE AI PROTOTYPE: RECYCL - Technical Report
*Generated: 2025-11-16 18:52:47*

## 1. Overview
This report summarizes the model and evaluation results for the recyclables classifier.

## 2. Artifacts
- Model: `models\recyclables_classifier.h5` (13.11 MB)
- Processed images: `data\processed\images.npy` — (2527, 224, 224, 3)
- Labels: `data\processed\labels.npy` — (2527,)
- Label map: `data\processed\label_map.npy` — {0: 'cardboard', 1: 'glass', 2: 'metal', 3: 'paper', 4: 'plastic', 5: 'trash'}

## 3. Model Summary
```
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Layer (type)        ┃ Output Shape   ┃  Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ mobilenetv2_1.00_2… │ (None, 7, 7,   │ 2,257,9… │
│ (Functional)        │ 1280)          │          │
├─────────────────────┼────────────────┼──────────┤
│ global_average_poo… │ (None, 1280)   │        0 │
│ (GlobalAveragePool… │                │          │
├─────────────────────┼────────────────┼──────────┤
│ dense (Dense)       │ (None, 256)    │  327,936 │
├─────────────────────┼────────────────┼──────────┤
│ dropout (Dropout)   │ (None, 256)    │        0 │
├─────────────────────┼────────────────┼──────────┤
│ dense_1 (Dense)     │ (None, 128)    │   32,896 │
├─────────────────────┼────────────────┼──────────┤
│ dropout_1 (Dropout) │ (None, 128)    │        0 │
├─────────────────────┼────────────────┼──────────┤
│ dense_2 (Dense)     │ (None, 6)      │      774 │
└─────────────────────┴────────────────┴──────────┘
 Total params: 2,619,592 (9.99 MB)
 Trainable params: 361,606 (1.38 MB)
 Non-trainable params: 2,257,984 (8.61 MB)
 Optimizer params: 2 (12.00 B)


```

## 4. Test Evaluation
- Test samples: 253
- Test accuracy: **84.58%**

### Classification Report
```
              precision    recall  f1-score   support

   cardboard       0.93      0.90      0.91        41
       glass       0.86      0.84      0.85        50
       metal       0.87      0.80      0.84        41
       paper       0.82      0.95      0.88        59
     plastic       0.79      0.84      0.81        49
       trash       0.83      0.38      0.53        13

    accuracy                           0.85       253
   macro avg       0.85      0.79      0.80       253
weighted avg       0.85      0.85      0.84       253

```

### Confusion Matrix
![Confusion Matrix](confusion_matrix_eval.png)

### 01 Sample Images
![01_sample_images.png](01_sample_images.png)

### 02 Training History
![02_training_history.png](02_training_history.png)
