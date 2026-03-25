# Image Processing & Pyramid Blending

A Python-based project focused on advanced image manipulation and multi-resolution blending techniques. This project implements core image processing algorithms from scratch using **NumPy**, demonstrating how to handle image data as multidimensional arrays.

---

## Key Features

### 1. Image Morphing & Neighborhood Operations
* Developed a generic **neighborhood-based operator** that applies functions (like `mean`) to local pixel clusters.
* Implemented manual **blurring and downsampling** logic to reduce image resolution while preserving data integrity.

### 2. Gaussian & Laplacian Pyramids
* **Gaussian Pyramid:** Constructed by sequentially blurring and downsampling images to create a multi-scale representation.
* **Laplacian Pyramid:** Built by calculating the difference between levels of the Gaussian pyramid, effectively capturing edge and detail information at various scales.
* **Image Reconstruction:** Implemented the reverse process to reconstruct an image from its Laplacian pyramid.



### 3. Multi-Resolution Blending
* **Naive Blending:** Standard mask-based blending.
* **Pyramid Blending:** A sophisticated blending technique that prevents visible seams by blending images across different frequency bands (pyramid levels) and reconstructing them into a single, seamless image.



---

## Technical Stack
* **Language:** Python
* **Core Libraries:**
    * `NumPy`: For complex matrix operations and algorithmic logic.
    * `imageio`: For reading and writing various image formats.
    * `Matplotlib`: For data visualization and result comparison.

---

##  How it Works
The core logic resides in the `pyramid_blending` function, which follows these steps:
1. **Decomposition:** Decomposes two input images into their respective **Laplacian pyramids**.
2. **Masking:** Decomposes the transition mask into a **Gaussian pyramid**.
3. **Blending:** Blends each level of the pyramids independently according to the mask level.
4. **Reconstruction:** Collapses the blended pyramid back into a final, high-resolution image, ensuring smooth transitions between the original images.

---

## Performance & Results
The implementation focuses on **vectorized operations** using NumPy to ensure efficient processing of large image matrices, avoiding slow Python loops where possible.

*Part of the "Introduction to Computing" course at Tel Aviv University (Final Grade: 96).*
