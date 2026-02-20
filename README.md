# 🚗 Driver Drowsiness Detection System

## 📌 Project Overview
The Driver Drowsiness Detection System is a real-time computer vision application designed to detect driver fatigue by monitoring eye movements through a webcam. When signs of drowsiness are detected, the system triggers an alert to warn the driver and help prevent accidents.

## 🎯 Objectives
- Monitor driver alertness in real time
- Detect prolonged eye closure using Eye Aspect Ratio (EAR)
- Generate an alert when the driver appears drowsy
- Improve road safety using a low-cost solution

## 🛠️ Technologies Used
- Python
- OpenCV
- MediaPipe
- Streamlit
- NumPy

## ⚙️ How It Works
1. The webcam captures live video frames.
2. MediaPipe detects facial landmarks, especially eye points.
3. Eye Aspect Ratio (EAR) is calculated from eye landmarks.
4. If EAR falls below a threshold for a certain time, the driver is considered drowsy.
5. An alert/buzzer is triggered to wake the driver.

## ▶️ How to Run the Project
1. Clone or download the project files.
2. Install the required libraries using:
