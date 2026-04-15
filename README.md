# N0VA - Neural Observation for Vehicular Analysis

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Latest-red.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.0%2B-green.svg)](https://opencv.org/)
[![YOLOv5](https://img.shields.io/badge/YOLOv5-Ultralytics-yellow.svg)](https://github.com/ultralytics/yolov5)
[![Ollama](https://img.shields.io/badge/Ollama-LLM-purple.svg)](https://ollama.ai/)
[![Discord](https://img.shields.io/badge/Discord-Webhooks-5865F2.svg)](https://discord.com/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific-013243.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

> An agentic system for real-time traffic and pedestrian management using inference-only computer vision.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [How to Run](#how-to-run)
- [Configuration](#configuration)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Overview

N0VA is an autonomous agent designed to provide intelligent traffic and pedestrian management without the need for resource-intensive model training. It leverages pre-trained computer vision models to perceptually analyze video feeds, identify vehicles and pedestrians, detect congestion, and flag anomalies in real-time.

The core problem this project addresses is the high computational barrier to entry for custom computer vision solutions. By adopting an inference-only approach, N0VA can be deployed on edge devices or standard cloud instances, making advanced traffic analysis accessible and resource-efficient.

## Key Features

- **Real-Time Object Detection**: Utilizes a pre-trained YOLOv5 model for high-speed, accurate detection of vehicles and pedestrians
- **Object Tracking**: Implements centroid-based tracking to assign persistent IDs to detected objects across frames
- **Traffic Heatmap Generation**: Real-time visualization of traffic density and movement patterns using accumulated centroid data
- **Intelligent Alert System**: LLM-powered alert generation with Discord webhook integration for automated notifications
- **Heuristic-Based Analysis**: Implements lightweight algorithms to analyze object counts and determine traffic status (e.g., Normal, Congested)
- **Agentic Framework**: Built with a modular structure featuring decision-making capabilities and communication agents
- **Automatic Video Scaling**: Intelligent frame resizing for high-resolution videos to optimize performance
- **Zero Training Required**: Operates entirely on pre-trained models, eliminating the need for data collection, annotation, and GPU-intensive training cycles
- **Highly Configurable**: Easily adjust model types, detection confidence, and congestion thresholds through a central configuration file

## Tech Stack

- **Python**: Core programming language
- **OpenCV**: For video processing and visualization
- **PyTorch**: For running the deep learning model inference
- **YOLOv5**: Pre-trained object detection model from Ultralytics
- **NumPy / Pandas**: For data manipulation and future analysis
- **Ollama**: Local LLM service for intelligent alert message generation
- **Discord Webhooks**: For real-time alert notifications
- **Python-dotenv**: Environment variable management for secure configuration

## Project Structure

The project is organized into a modular structure to separate concerns and improve maintainability.

```
N0VA/
├── main.py                  # Main script to launch the application
├── requirements.txt         # List of all Python dependencies
├── README.md               # This file
├── vision/
│   ├── detection.py        # Handles real-time object detection using YOLOv5
│   ├── tracking.py         # Centroid-based object tracking implementation
│   └── visualizer.py       # Heatmap generation and tracking visualization
├── analysis/
│   └── heuristics.py       # Congestion detection logic and status display
├── agent/
│   ├── decision_maker.py   # Core agent logic with alert cooldown management
│   └── communication.py    # LLM-powered alert generation and Discord integration
├── core/
│   ├── config.py           # Central configuration file
│   └── video_handler.py    # Video stream management with auto-scaling
└── data/
    └── sample_traffic.mp4  # Placeholder for test video files
```

## Setup and Installation

Follow these steps to get the project up and running on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/meghmavani/N0VA.git
cd N0VA
```

### 2. Create a Virtual Environment (Recommended)

**For Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**For macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install all required packages using the requirements.txt file:

```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables

Create a `.env` file in the root directory for optional Discord notifications:

```bash
DISCORD_WEBHOOK_URL="your_discord_webhook_url_here"
```

### 5. Setup Local LLM (Optional)

For intelligent alert generation, install and run Ollama:

1. Download and install [Ollama](https://ollama.ai/)
2. Pull the required model:
```bash
ollama pull llama3:8b
```

### 6. Download a Test Video

Place a video file of a traffic scene inside the `/data` directory and rename it to `traffic.mp4`, or update the `VIDEO_SOURCE` path in `/core/config.py` to point to your file.

## How to Run

Execute the main script from the root directory of the project:

```bash
python main.py
```

The application will:
1. Initialize the video handler, object detector, tracker, and visualizer
2. Load the YOLOv5 model and configure detection parameters
3. Open a window displaying the video feed with:
   - Real-time bounding boxes around detected objects
   - Object tracking IDs
   - Traffic density heatmap overlay
   - Current congestion status
4. Generate alerts when congestion is detected (if Discord webhook is configured)

Press `q` to exit the application.

## Configuration

All key parameters can be adjusted in the `/core/config.py` file:

| Parameter | Description | Default | Options |
|-----------|-------------|---------|---------|
| `VIDEO_SOURCE` | Path to video file or webcam | `"./data/traffic.mp4"` | File path or `0` for webcam |
| `YOLO_MODEL_NAME` | YOLOv5 model variant | `'yolov5s'` | `yolov5s`, `yolov5m`, `yolov5l`, `yolov5x` |
| `CONFIDENCE_THRESHOLD` | Detection confidence threshold | `0.45` | `0.0` to `1.0` |
| `CLASSES_TO_DETECT` | COCO dataset class IDs | `[0, 2, 3, 5, 7]` | Person, Car, Motorcycle, Bus, Truck |
| `CONGESTION_COUNT_THRESHOLD` | Object count for congestion alert | `10` | Any positive integer |

### Alert System Configuration

The alert system supports:
- **Alert Cooldown**: 30-second minimum interval between alerts (configurable in `DecisionMaker`)
- **LLM Integration**: Automatic fallback to rule-based messages if Ollama is unavailable
- **Discord Integration**: Optional webhook notifications for real-time alerts

### Video Processing

The system automatically:
- Resizes high-resolution videos to 1920px width for optimal performance
- Maintains aspect ratio during resizing
- Handles various video formats supported by OpenCV

## System Architecture

N0VA follows a modular agentic architecture:

```
Input Video → Object Detection → Object Tracking → Analysis → Decision Making → Communication
     ↓              ↓               ↓              ↓            ↓              ↓
Video Handler → YOLOv5 Model → Centroid Tracker → Heuristics → Alert Agent → Discord/Console
     ↓              ↓               ↓              ↓
Visualizer ←── Bounding Boxes ←── Object IDs ←── Heatmap
```

### Core Components

1. **Vision Pipeline**: Object detection, tracking, and visualization
2. **Analysis Engine**: Traffic status assessment using configurable heuristics
3. **Agentic Decision Maker**: Intelligent alert management with cooldown periods
4. **Communication Agent**: LLM-powered message generation and multi-channel delivery

## Roadmap

This project serves as the foundation for a more advanced agentic system. Future enhancements include:

### Completed Features
- [x] **Object Tracking**: Centroid-based tracking with persistent IDs
- [x] **Heatmap Generation**: Real-time traffic density visualization
- [x] **LLM-Powered Alerts**: Ollama integration for intelligent notifications


### Planned Enhancements
- [ ] **Advanced Tracking**: Implement DeepSORT or ByteTrack for improved accuracy
- [ ] **Anomaly Detection**: Use statistical methods to identify unusual events like accidents or stopped vehicles
- [ ] **Multi-Camera Support**: Extend to handle multiple video streams simultaneously
- [ ] **Historical Analytics**: Store and analyze traffic patterns over time
- [ ] **Web Dashboard**: Create a React or Streamlit frontend to display analytics and visualizations
- [ ] **API Integration**: RESTful API for external system integration
- [ ] **Edge Deployment**: Optimize for deployment on edge devices like Raspberry Pi

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Troubleshooting

### Common Issues

1. **"Cannot open video source" error**
   - Ensure the video file path in `config.py` is correct
   - Verify the video file format is supported by OpenCV
   - For webcam use, ensure no other application is using the camera

2. **Low detection accuracy**
   - Adjust `CONFIDENCE_THRESHOLD` in `config.py` (lower values = more detections)
   - Try a larger YOLOv5 model (`yolov5m` or `yolov5l`) for better accuracy

3. **Performance issues**
   - Use `yolov5s` for faster processing
   - Ensure video resolution is reasonable (system auto-scales to 1920px width)
   - Consider reducing `max_disappeared` parameter in tracker for faster processing

4. **LLM alerts not working**
   - Verify Ollama is installed and running
   - Check that `llama3:8b` model is downloaded
   - System falls back to rule-based messages if LLM is unavailable

5. **Discord notifications not working**
   - Verify `DISCORD_WEBHOOK_URL` is correctly set in `.env` file
   - Test webhook URL independently to ensure it's valid

## Performance Optimization

- **Model Selection**: Use `yolov5s` for speed, `yolov5l` for accuracy
- **Resolution**: High-resolution videos are automatically downscaled
- **Tracking**: Adjust `max_disappeared` parameter based on video frame rate
- **Heatmap**: Modify `alpha` decay factor in visualizer for performance vs. accuracy trade-off

## License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.

---

**Made with care for intelligent traffic management**
