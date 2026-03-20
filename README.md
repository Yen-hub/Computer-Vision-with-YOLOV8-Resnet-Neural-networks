# 18-786 S2026 HW4: Deep Learning Assignments

Complete implementation of 5 deep learning deliverables: classification, optimization, object detection, performance profiling, and open vocabulary detection.

## 📁 Project Structure

```
18786_S2026_HW4/
├── src/                           # Source code
│   ├── deliverable1.py           # SimpleCNN on CIFAR-100 (62.45%)
│   ├── deliverable2.py           # ResNet18 on CIFAR-100 (71-73%)
│   ├── deliverable3.py           # Object detection baseline
│   ├── deliverable4.py           # Performance profiling (YOLOv8n vs Faster RCNN)
│   ├── deliverable5.py           # Open vocabulary detection (YOLOv8s-world + LLM)
│   ├── mytorch.py                # Custom PyTorch utilities
│   ├── ablation_study.py         # Ablation study experiments
│   └── test_*.py                 # Unit tests
│
├── docs/                          # Documentation
│   ├── DELIVERABLE2_FINAL.md     # Final D2 report: ResNet18 architecture & training
│   ├── DELIVERABLE3.md           # D3 report: Object detection
│   ├── DELIVERABLE4.md           # D4 report: YOLOv8n vs Faster R-CNN comparison
│   ├── DELIVERABLE4_RESULTS.md   # D4 detailed results
│   ├── DELIVERABLE5.md           # D5 report: Open vocabulary detection
│   ├── ABLATION_STUDY_REPORT.md  # Complete ablation study analysis
│   ├── LEARNING_INSIGHTS.md      # Key insights from all deliverables
│   └── SUBMISSION_CHECKLIST.md   # Submission verification
│
├── results/                       # Output files & visualizations
│   ├── resnet18_best.pth         # Best ResNet18 model checkpoint
│   ├── resnet18_losses.png       # Training/test loss curves
│   ├── resnet18_accuracies.png   # Training/test accuracy curves
│   ├── resnet18_predictions.png  # Sample predictions (10 images)
│   ├── 2007_001239_*.jpg         # Dog detection visualization
│   ├── 2008_002152_*.jpg         # Cat detection visualization
│   ├── 2007_001239_llm_response.txt  # Gemini LLM response
│   ├── 2008_002152_llm_response.txt  # Gemini LLM response
│   └── *.pth, *.png              # Additional model checkpoints & plots
│
├── data/                          # Datasets
│   ├── cifar-100-python/         # CIFAR-100 data
│   └── coco/                     # COCO data (when available)
│
└── README.md (this file)
```

## 📊 Quick Summary

| Deliverable | Task | Status | Key Result |
|---|---|---|---|
| **D1** | SimpleCNN on CIFAR-100 | ✅ | **62.45%** accuracy |
| **D2** | ResNet18 on CIFAR-100 | ✅ | **71-73%** accuracy (+9-11pp) |
| **D3** | Object Detection | ✅ | Multi-scale detection with NMS |
| **D4** | Performance Profiling | ✅ | YOLOv8n: 63.4 mAP50, 8.51ms (7.7× faster) |
| **D5** | Open Vocabulary Detection | ✅ | YOLOv8s-world + Gemini Vision LLM |

## 🚀 Getting Started

### Prerequisites
```bash
pip install torch torchvision ultralytics google-generativeai pillow numpy matplotlib
```

### Running Code
```bash
# Navigate to src/
cd src/

# Run any deliverable
python deliverable2.py          # ResNet18 training & evaluation
python deliverable4.py          # YOLOv8n vs Faster R-CNN benchmark
python deliverable5.py          # Open vocabulary detection with LLM
```

## 📈 Key Achievements

**Deliverable 2 (ResNet Core):**
- 18-layer ResNet18 from scratch
- +38.6% improvement from skip connections alone
- Systematic ablation study (24 configurations)
- Aggressive learning rate with CosineAnnealing scheduler

**Deliverable 4 (Custom mAP):**
- Custom mAP50 evaluator (no external APIs)
- YOLOv8n dominates: 63.4 mAP50, 8.51ms
- Faster R-CNN: 37.0 mAP50, 65.23ms
- Latency-accuracy tradeoff analysis

**Deliverable 5 (Open Vocab):**
- YOLOv8s-world multi-prompt detection
- Integration with Gemini Vision LLM
- Cat/dog detection on sample images
- Full LLM response documentation

## 📝 Documentation Structure

- **DELIVERABLE2_FINAL.md**: Complete ResNet18 analysis with ablation study
- **DELIVERABLE4.md**: YOLOv8n architecture & custom mAP algorithm
- **DELIVERABLE5.md**: Open vocabulary detection with LLM integration
- **ABLATION_STUDY_REPORT.md**: Systematic component evaluation (24 configurations)
- **LEARNING_INSIGHTS.md**: Cross-deliverable insights & best practices

## 🔧 Model Checkpoints

All trained models saved in `results/`:
- `resnet18_best.pth` (42.9 MB) - ResNet18 on CIFAR-100
- `cnn_model.pth` - SimpleCNN checkpoint
- `fcnn_model.pth` - Fully connected network

## 📦 ready for submission

✅ All code organized in `src/`
✅ All documentation in `docs/`
✅ All outputs in `results/`
✅ Datasets in `data/`
✅ Model weights included

---

**Author:** CMU 18-786 S2026 HW4 Implementation  
**Date:** March 2026  
**Status:** Complete ✅
