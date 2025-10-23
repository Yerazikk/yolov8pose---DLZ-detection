#!/bin/bash
# Setup script for Landing Zone Detection on Raspberry Pi

echo "=========================================="
echo "Landing Zone Detection - Raspberry Pi Setup"
echo "=========================================="
echo ""

# Update system
echo "Step 1: Updating system packages..."
sudo apt-get update
sudo apt-get upgrade -y

# Install Python dependencies
echo ""
echo "Step 2: Installing Python dependencies..."
sudo apt-get install -y python3-pip python3-opencv python3-numpy

# Install picamera2
echo ""
echo "Step 3: Installing Picamera2..."
sudo apt-get install -y python3-picamera2

# Install ultralytics (YOLO)
echo ""
echo "Step 4: Installing Ultralytics YOLO..."
pip3 install ultralytics --break-system-packages

# Alternative: Use virtual environment (recommended)
# python3 -m venv ~/landing_zone_env
# source ~/landing_zone_env/bin/activate
# pip install ultralytics opencv-python picamera2

# Create directory for models
echo ""
echo "Step 5: Creating directories..."
mkdir -p ~/landing_zone_detection/models
mkdir -p ~/landing_zone_detection/outputs

# Copy the detection script
if [ -f "realtime_detection_pi.py" ]; then
    cp realtime_detection_pi.py ~/landing_zone_detection/
    chmod +x ~/landing_zone_detection/realtime_detection_pi.py
    echo "Detection script copied to ~/landing_zone_detection/"
else
    echo "Warning: realtime_detection_pi.py not found in current directory"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Copy your trained model (best.pt) to ~/landing_zone_detection/models/"
echo "2. Run: python3 ~/landing_zone_detection/realtime_detection_pi.py --model ~/landing_zone_detection/models/best.pt"
echo ""
echo "For help: python3 ~/landing_zone_detection/realtime_detection_pi.py --help"
echo ""
