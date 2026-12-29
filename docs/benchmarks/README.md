
# Software Performance Benchmarks

## Overview

Multiple computer vision models were evaluated to
investigate computational efficiency, inference latency,
memory consumption, and real-time video processing.

## Testing Configuration

- Resolution: 640 x 480
- Detection confidence threshold: 0.35
- Inference device: CPU
- Programming language: Python
- Framework: Ultralytics and OpenCV

## Model Performance Comparison

| Metric | YOLOv8n | YOLO11n | YOLO11s |
|---|---:|---:|---:|
| Average inference latency | 27.71 ms | 27.89 ms | 53.83 ms |
| P95 inference latency | 29.04 ms | 29.52 ms | 58.43 ms |
| Camera capture FPS | 28.69 | 28.88 | 17.66 |
| Reported processing FPS | 32.87 | 33.10 | 19.28 |
| Memory consumption | ~400 MB | ~405 MB | ~478 MB |
| Experiment duration | 49.58 s | 50.62 s | 68.19 s |
| Frames processed | 1,372 | 1,379 | 1,147 |

## Experimental Methodology

A custom Python benchmarking utility was developed
to collect runtime statistics and export experimental
results for subsequent analysis.

Metrics include average inference latency, percentile
latency, frame rates, memory consumption, and total
experiment duration.

## Measurement Limitations

Reported processing FPS and camera capture FPS represent
different measurements and should not be interpreted
as equivalent to end-to-end throughput.

Results are hardware-dependent and represent individual
experimental runs rather than standardized model benchmarks.

## Benchmark Reports

Original standalone vision benchmark reports and
supporting visualizations will be maintained in the
following directories:

- `reports/` — Experimental reports
- `charts/` — Performance visualizations

## Development Status

Additional experimental results and documentation
will be published as development progresses.
