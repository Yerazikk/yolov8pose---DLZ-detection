# Landing Zone Detection on Raspberry Pi

Real-time pose detection for landing zones using YOLOv8 and Raspberry Pi Camera.

## Hardware Requirements

- Raspberry Pi 4 (recommended) or Pi 5
- Raspberry Pi Camera Module (V2, V3, or HQ Camera)
- MicroSD card (16GB+ recommended)
- Power supply

## Software Requirements

- Raspberry Pi OS (64-bit recommended)
- Python 3.7+
- Pi Camera 2
- OpenCV
- Ultralytics YOLO

## Quick Setup

### 1. Transfer files to Raspberry Pi

```bash
# From your computer, copy files to Pi
scp realtime_detection_pi.py pi@raspberrypi.local:~/
scp simple_detection.py pi@raspberrypi.local:~/
scp setup_pi.sh pi@raspberrypi.local:~/
scp best.pt pi@raspberrypi.local:~/  # Your trained model
```

### 2. Run setup script on Pi

```bash
ssh pi@raspberrypi.local
chmod +x setup_pi.sh
./setup_pi.sh
```

### 3. Test camera

```bash
# Test if camera is detected
libcamera-hello
```

## Usage

### Option 1: Simple Detection (Easiest)

Edit `simple_detection.py` to set your model path, then run:

```bash
python3 simple_detection.py
```

**Controls:**
- `q` - Quit

### Option 2: Advanced Detection (Full Features)

```bash
python3 realtime_detection_pi.py --model best.pt
```

**Controls:**
- `q` - Quit
- `s` - Save current frame
- `p` - Pause/Resume

**Advanced Options:**

```bash
# Change confidence threshold
python3 realtime_detection_pi.py --model best.pt --conf 0.5

# Change camera resolution
python3 realtime_detection_pi.py --model best.pt --resolution 1280 720

# Run headless (no display, for SSH)
python3 realtime_detection_pi.py --model best.pt --no-display

# Save output video
python3 realtime_detection_pi.py --model best.pt --save --output landing_zone.avi

# See all options
python3 realtime_detection_pi.py --help
```

## Manual Installation

If the setup script doesn't work:

```bash
# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Install dependencies
sudo apt-get install -y python3-pip python3-opencv python3-numpy python3-picamera2

# Install YOLO
pip3 install ultralytics --break-system-packages
```

## Using Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv ~/landing_zone_env
source ~/landing_zone_env/bin/activate

# Install packages
pip install ultralytics picamera2 opencv-python

# Run detection
python3 realtime_detection_pi.py --model best.pt
```

## Troubleshooting

### Camera not detected

```bash
# Check if camera is connected
vcgencmd get_camera

# Should show: supported=1 detected=1

# Enable camera in config
sudo raspi-config
# Navigate to: Interface Options > Camera > Enable
```

### Import errors

```bash
# If picamera2 import fails
sudo apt-get install python3-picamera2

# If cv2 import fails
sudo apt-get install python3-opencv
```

### Low FPS / Slow performance

```bash
# Use smaller model
python3 realtime_detection_pi.py --model best.pt --resolution 320 240

# Reduce camera resolution
python3 realtime_detection_pi.py --model best.pt --resolution 416 416

# Use nano model instead of small/medium during training
```

### Display not working over SSH

```bash
# Enable X11 forwarding
ssh -X pi@raspberrypi.local

# Or run in headless mode
python3 realtime_detection_pi.py --model best.pt --no-display
```

## Performance Tips

1. **Use smaller models**: Train with `yolov8n-pose` (nano) instead of larger models
2. **Lower resolution**: Use 416x416 or 320x240 for faster inference
3. **Optimize model**: Export to TFLite or ONNX for better performance
4. **Overclock Pi**: Increase CPU/GPU frequency (with proper cooling)
5. **Use Pi 5**: Significantly faster than Pi 4

## Model Export for Better Performance

Export your model to TFLite for faster inference:

```python
from ultralytics import YOLO

model = YOLO('best.pt')
model.export(format='tflite')
```

Then modify the detection script to use the `.tflite` model.

## File Structure

```
~/landing_zone_detection/
├── realtime_detection_pi.py  # Full-featured detection script
├── simple_detection.py        # Simple detection script
├── models/
│   └── best.pt               # Your trained model
└── outputs/
    └── (saved frames and videos)
```

## Features

### realtime_detection_pi.py (Advanced)

- Real-time detection with Pi Camera
- FPS counter
- Keypoint visualization (4 corners of landing zone)
- Bounding box with confidence scores
- Save frames (press 's')
- Pause/resume (press 'p')
- Save output video
- Headless mode support
- Configurable via command-line arguments

### simple_detection.py (Beginner-Friendly)

- Minimal code, easy to understand
- Real-time detection
- Basic visualization
- Easy to modify

## Example Output

The detection will show:
- Green bounding box around landing zone
- 4 colored keypoints (corners of landing zone)
- Lines connecting keypoints
- Confidence score
- FPS counter

## Next Steps

- Adjust confidence threshold for your use case
- Modify colors and visualization in the script
- Add GPIO output to control other devices based on detection
- Implement distance estimation using keypoint positions
- Add data logging for detected landing zones

## Support

For issues:
1. Check camera connection: `vcgencmd get_camera`
2. Verify model path is correct
3. Ensure sufficient lighting for camera
4. Check Pi temperature: `vcgencmd measure_temp`
