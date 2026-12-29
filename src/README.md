
# Software Development

## Overview

The software was developed in Python and incorporates
computer vision, graphical user interfaces, hardware
communication, and experimental performance monitoring.

Development follows an iterative engineering approach,
using quantitative benchmarking to evaluate software
performance, computational efficiency, and reliability.

The project explores the integration of computer vision,
robotics, and mechanical systems within a unified
software architecture.

## Technologies Used

| Technology | Application |
|---|---|
| Python | Primary programming language |
| OpenCV | Computer vision and image processing |
| Ultralytics YOLO11n | Neural network-based object detection |
| ByteTrack | Early multi-object tracking experiments |
| CSRT | Visual tracking experiments |
| Lucas-Kanade | Optical flow |
| NumPy | Numerical computation |
| RANSAC | Robust transformation estimation |
| Tkinter | Graphical user interface |
| Pillow | Image visualization |
| Hiwonder SDK | Hardware communication |
| psutil | System resource monitoring |
| CSV | Experimental data logging |
| Threading | Concurrent software operations |

## Software Architecture

The software incorporates several functional areas:

- Computer vision and image processing
- Graphical user interface
- Hardware communication
- Camera feed acquisition and visualization
- Runtime performance monitoring
- Experimental data collection and export

## Software Development History

### Phase 1 — Manual Control Interface

Developed a Python-based graphical interface for
hardware communication, manual operation, and live
camera visualization.

### Phase 2 — Computer Vision Research

Evaluated multiple YOLO model variants and visual
tracking algorithms to investigate differences in
computational cost, detection performance, and
runtime behavior.

### Phase 3 — Algorithm Evaluation

Conducted experiments involving ByteTrack, CSRT,
and Lucas-Kanade optical flow.

Compared alternative computer vision approaches
through quantitative testing and iterative software
development.

### Phase 4 — Performance Benchmarking

Developed a custom benchmarking system to collect
runtime statistics, computational resource usage,
and experimental performance data.

## Performance Evaluation

The benchmarking system collects:

- Camera capture frame rate
- Software processing frame rate
- Average neural network inference latency
- 95th percentile inference latency
- CPU utilization
- Memory consumption
- Visual tracking statistics
- Experimental runtime

Experimental data is exported in CSV and plain-text
formats for subsequent analysis and comparison.

Detailed benchmark reports will be available in the
[Benchmark Documentation](../docs/benchmarks/) directory.

## Engineering Challenges

Throughout development, several engineering challenges
were investigated:

- Balancing computational cost and visual performance
- Managing concurrent software operations
- Maintaining a responsive graphical interface
- Evaluating alternative computer vision algorithms
- Measuring performance under varying test conditions
- Integrating software and mechanical components

## Source Code

The repository includes standalone computer vision
demonstrations and technical documentation.

| File | Description |
|---|---|
| `demos/turret_vision.py` | Standalone YOLO object detection demonstration |
| `README.md` | Software documentation |

## Development Status

The project remains under active development, with
continued work focused on:

- Software documentation
- Experimental validation
- Code organization and maintainability
- Performance analysis
- Mechanical and software integration documentation
- Demonstration videos

Additional documentation and experimental results
will be published as development progresses.
