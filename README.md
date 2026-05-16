# Lunar Landing Site Risk Analysis using Computer Vision

## Overview

This project analyzes real lunar surface images to identify safer landing regions for autonomous lunar landers using traditional computer vision and image processing techniques.

The system evaluates terrain safety by analyzing:

* Surface roughness
* Edge density
* Shadow regions
* Terrain risk distribution

A continuous risk map is generated to classify the lunar surface into safer and riskier landing areas.

---

## Objectives

* Preprocess lunar surface images
* Detect hazardous terrain features
* Generate continuous terrain risk maps
* Support autonomous landing decision-making

---

## Dataset

The project uses real lunar surface images collected from NASA/LROC lunar imagery sources.

* Total images used: 20
* Images contain different terrain conditions including:

  * Craters
  * Shadows
  * Rough surfaces
  * Flat regions

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Matplotlib

---

## Image Processing Pipeline

### 1. Image Preprocessing

The input image is enhanced before analysis.

Techniques used:

* Grayscale conversion
* Median filtering
* CLAHE contrast enhancement
* Sharpening
* Intensity normalization
* Gamma correction

---

### 2. Edge Detection

Canny edge detection is used to identify strong terrain discontinuities.

Higher edge density usually indicates:

* Craters
* Rocks
* Uneven terrain

---

### 3. Roughness Analysis

Surface roughness is estimated using local intensity variations.

Gaussian smoothing is applied to spread terrain risk around hazardous regions.

---

### 4. Shadow Detection

Dark shadow regions are detected because they can hide unknown hazards and reduce visibility for safe landing.

---

### 5. Continuous Risk Mapping

Different terrain features are combined into a weighted risk score:

* Roughness
* Edge density
* Shadows

The final output is a continuous risk heatmap.

---

### 6. Landing Decision Analysis

The terrain is analyzed to determine:

* Safer regions
* Moderate-risk regions
* Unsafe regions

---

## Example Outputs

The system generates:

* Preprocessed images
* Edge maps
* Roughness maps
* Shadow maps
* Continuous decision maps

---

## Future Improvements

Possible future enhancements:

* Crater detection using deep learning
* CNN-based terrain classification
* Larger lunar datasets
* Real-time landing simulation
* Hazard segmentation models

---

## Applications

* Autonomous lunar landing systems
* Space robotics
* Planetary surface analysis
* Terrain safety assessment

---

## Author

Ravindi Dhananjana

UG-BSc (Hons) in Computer Science with AI

