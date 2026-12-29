cat > complete_system_with_orientation.py << 'EOF'
#!/usr/bin/env python3
"""
MyCobot 280 - Complete System with Orientation Detection
- Visual markers for pick position
- Cube orientation detection
- Automatic gripper adjustment
- RED → RIGHT, BLUE → LEFT
"""

from flask import Flask, render_template_string, Response, jsonify
from pymycobot import MyCobot
import cv2
import numpy as np
import time
import math
import threading

app = Flask(__name__)

# ==============================================================
# ROBOT SETUP
# ==============================================================
robot = MyCobot('/dev/ttyTHS1', 1000000)

# Base positions (degrees)
HOME = [-82.5, -0.5, -3.8, -5.4, -5.6, 148.2]
APPROACH = [-82.5, -65.5, -15.0, -5.4, -5.6, 153.2]
PICK_BASE = [-82.5, -65.5, -8.8, -5.4, -5.6, 153.2]
PLACE_RIGHT = [7.5, -96.4, -12.3, 13.6, -4.3, 148.2]
PLACE_LEFT = [-166.2, -96.4, -12.3, 13.6, -4.3, 148.2]

# HSV color ranges
RED_LOWER1 = [0, 100, 80]
RED_UPPER1 = [10, 255, 255]
RED_LOWER2 = [170, 100, 80]
RED_UPPER2 = [179, 255, 255]
BLUE_LOWER = [95, 80, 80]
BLUE_UPPER = [145, 255, 255]
MIN_AREA = 300

# Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Robot state
robot_busy = False
current_status = {"state": "ready", "last_pick": None}

# ==============================================================
# ORIENTATION DETECTION
# ==============================================================
def get_object_orientation(contour):
    """Calculate object orientation using minAreaRect"""
    if len(contour) < 5:
        return 0
    
    rect = cv2.minAreaRect(contour)
    angle = rect[2]
    
    # Normalize angle to -90 to 90
    if angle > 90:
        angle = angle - 180
    
    # Convert to -45 to 45 range (for gripper adjustment)
    if angle > 45:
        angle = angle - 90
    elif angle < -45:
        angle = angle + 90
    
    return angle

def get_cube_corners(contour):
    """Get 4 corners of the cube"""
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    
    if len(approx) == 4:
        return approx.reshape(4, 2)
    else:
        # Fallback to bounding box
        x, y, w, h = cv2.boundingRect(contour)
        return np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])

def adjust_pick_angle(orientation_deg):
    """Convert orientation angle to gripper rotation adjustment"""
    # Map -45 to +45 degrees to -30 to +30 degrees gripper adjustment
    adjustment = max(-30, min(30, orientation_deg * 0.7))
    return adjustment

# ==============================================================
# ROBOT MOVEMENTS
# ==============================================================
def go_home():
    global robot_busy
    if robot_busy:
        return False
    robot_busy = True
    try:
        robot.send_angles(HOME, 40)
        time.sleep(2)
        return True
    finally:
        robot_busy = False

def open_gripper():
    robot.set_gripper_value(100, 50)
    time.sleep(1)
    return True

def close_gripper():
    robot.set_gripper_value(0, 50)
    time.sleep(1.5)
    return True

def pick_object_with_orientation(orientation_deg=0):
    """Pick object with gripper adjusted for orientation"""
    global robot_busy
    if robot_busy:
        return False
    robot_busy = True
    
    try:
        # Calculate gripper rotation adjustment
        grip_adjust = adjust_pick_angle(orientation_deg)
        
        # Create adjusted pick position
        pick_pos = PICK_BASE.copy()
        pick_pos[5] = PICK_BASE[5] + grip_adjust  # Adjust joint 6
        
        print(f"  Orientation: {orientation_deg:.1f}°, Gripper adjust: {grip_adjust:.1f}°")
        
        # Execute pick sequence
        open_gripper()
        
        # Approach
        robot.send_angles(APPROACH, 30)
        time.sleep(2)
        
        # Pick with adjusted orientation
        robot.send_angles(pick_pos, 20)
        time.sleep(2)
        
        # Close gripper
        close_gripper()
        
        # Lift
        current = robot.get_angles()
        lift_pos = current.copy()
        lift_pos[2] -= 10
        robot.send_angles(lift_pos, 30)
        time.sleep(1)
        
        return True
    finally:
        robot_busy = False

def place_object(side):
    """Place object on specified side"""
    global robot_busy
    if robot_busy:
        return False
    robot_busy = True
    
    try:
        place_pos = PLACE_RIGHT if side == 'right' else PLACE_LEFT
        side_name = "RIGHT" if side == 'right' else "LEFT"
        
        print(f"  Placing on {side_name} side")
        
        robot.send_angles(HOME, 40)
        time.sleep(2)
        robot.send_angles(place_pos, 30)
        time.sleep(2.5)
        open_gripper()
        time.sleep(1)
        robot.send_angles(HOME, 40)
        time.sleep(2)
        
        return True
    finally:
        robot_busy = False

def pick_and_place(color, orientation_deg=0):
    """Complete pick and place with orientation"""
    side = 'right' if color == 'red' else 'left'
    
    if pick_object_with_orientation(orientation_deg):
        time.sleep(0.5)
        return place_object(side)
    return False

# ==============================================================
# CAMERA PROCESSING
# ==============================================================
def detect_objects_with_orientation(frame):
    """Detect objects and calculate orientation"""
    if frame is None:
        return [], frame
    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    detected = []
    
    # Red detection
    mask_r1 = cv2.inRange(hsv, np.array(RED_LOWER1), np.array(RED_UPPER1))
    mask_r2 = cv2.inRange(hsv, np.array(RED_LOWER2), np.array(RED_UPPER2))
    mask_red = cv2.bitwise_or(mask_r1, mask_r2)
    
    # Blue detection
    mask_blue = cv2.inRange(hsv, np.array(BLUE_LOWER), np.array(BLUE_UPPER))
    
    # Process masks
    for mask, color in [(mask_red, 'red'), (mask_blue, 'blue')]:
        # Clean mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for c in contours:
            area = cv2.contourArea(c)
            if area > MIN_AREA:
                # Get orientation
                orientation = get_object_orientation(c)
                
                # Get bounding box
                x, y, w, h = cv2.boundingRect(c)
                
                # Get corners
                corners = get_cube_corners(c)
                
                detected.append({
                    'color': color,
                    'bbox': (x, y, w, h),
                    'center': (x + w//2, y + h//2),
                    'area': area,
                    'orientation': orientation,
                    'corners': corners
                })
                
                # Draw on frame
                color_bgr = (0, 0, 255) if color == 'red' else (255, 0, 0)
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x+w, y+h), color_bgr, 2)
                
                # Draw orientation line
                angle_rad = math.radians(orientation)
                line_len = max(w, h) // 2
                cx, cy = x + w//2, y + h//2
                end_x = int(cx + line_len * math.cos(angle_rad))
                end_y = int(cy + line_len * math.sin(angle_rad))
                cv2.line(frame, (cx, cy), (end_x, end_y), (0, 255, 255), 3)
                
                # Draw corners
                for corner in corners:
                    cv2.circle(frame, tuple(corner.astype(int)), 4, (0, 255, 0), -1)
                
                # Draw label with orientation
                label = f"{color.upper()} ({orientation:.0f}°)"
                cv2.putText(frame, label, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)
    
    # Draw pick position marker (white square)
    draw_pick_marker(frame)
    
    return detected, frame

def draw_pick_marker(frame):
    """Draw white chalk square for pick position"""
    h, w = frame.shape[:2]
    
    # Pick position (center of frame - adjust as needed)
    pick_x = w // 2
    pick_y = h // 2 + 50
    
    # Draw square
    square_size = 60
    top_left = (pick_x - square_size//2, pick_y - square_size//2)
    bottom_right = (pick_x + square_size//2, pick_y + square_size//2)
    
    # White chalk effect (thick, semi-transparent)
    cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), 3)
    cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), 1)
    
    # Draw crosshair
    cv2.line(frame, (pick_x - 20, pick_y), (pick_x + 20, pick_y), (255, 255, 255), 2)
    cv2.line(frame, (pick_x, pick_y - 20), (pick_x, pick_y + 20), (255, 255, 255), 2)
    
    # Label
    cv2.putText(frame, "PICK POSITION", (pick_x - 60, pick_y - 35),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return (pick_x, pick_y)

def generate_frames():
    """Generate video frames with detection"""
    last_detection = None
    
    while True:
        ret, frame = cap.read()
        if ret:
            detected, frame = detect_objects_with_orientation(frame)
            
            # Add status overlay
            status = "BUSY" if robot_busy else "READY"
            cv2.putText(frame, f"Robot: {status}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Objects: {len(detected)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show detected orientation
            if detected:
                best = detected[0]  # Largest object
                cv2.putText(frame, f"Orientation: {best['orientation']:.1f} deg", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                last_detection = best
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        time.sleep(0.033)

# ==============================================================
# WEB INTERFACE
# ==============================================================
HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>MyCobot 280 - Smart Pick & Place</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
               background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
               color: #eee; margin: 0; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { text-align: center; margin-bottom: 10px; }
        .subtitle { text-align: center; color: #888; margin-bottom: 20px; }
        .video-container { background: #000; border-radius: 10px; overflow: hidden; margin-bottom: 20px; }
        .video-feed { width: 100%; display: block; }
        .controls { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin: 20px 0; }
        button { padding: 12px 24px; font-size: 16px; border: none; border-radius: 8px;
                 cursor: pointer; transition: transform 0.2s; font-weight: bold; }
        button:hover { transform: translateY(-2px); }
        .btn-home { background: #4CAF50; color: white; }
        .btn-red { background: #f44336; color: white; }
        .btn-blue { background: #2196F3; color: white; }
        .btn-grip { background: #FF9800; color: white; }
        .status { background: rgba(0,0,0,0.7); padding: 15px; border-radius: 8px;
                  text-align: center; margin: 20px 0; font-family: monospace; }
        .info { background: rgba(0,0,0,0.5); padding: 10px; border-radius: 8px;
                margin-top: 10px; text-align: center; font-size: 14px; }
        .orientation { color: #00ff00; font-weight: bold; }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        .busy { animation: pulse 1s infinite; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 MyCobot 280 - Smart Pick & Place</h1>
        <div class="subtitle">RED → RIGHT | BLUE → LEFT | Auto Orientation Detection</div>
        
        <div class="video-container">
            <img id="videoFeed" class="video-feed" src="/video_feed" alt="Camera Feed">
        </div>
        
        <div class="status" id="status">
            Robot: READY | Orientation: --°
        </div>
        
        <div class="controls">
            <button class="btn-home" onclick="goHome()">🏠 Go Home</button>
            <button class="btn-grip" onclick="openGripper()">✋ Open Gripper</button>
            <button class="btn-grip" onclick="closeGripper()">👊 Close Gripper</button>
            <button class="btn-red" onclick="pickRed()">🔴 Pick RED → RIGHT</button>
            <button class="btn-blue" onclick="pickBlue()">🔵 Pick BLUE → LEFT</button>
        </div>
        
        <div class="info">
            <span>📐 White square = pick position</span> |
            <span>🟡 Yellow line = object orientation</span> |
            <span>🟢 Green dots = cube corners</span>
        </div>
    </div>
    
    <script>
        let currentOrientation = 0;
        
        async function updateStatus(status) {
            document.getElementById('status').innerHTML = `Robot: ${status}`;
            const video = document.getElementById('videoFeed');
            if (status === 'BUSY') {
                video.classList.add('busy');
            } else {
                video.classList.remove('busy');
            }
        }
        
        async function goHome() {
            updateStatus('BUSY - Moving to home...');
            const res = await fetch('/api/home');
            const data = await res.json();
            updateStatus('READY');
            alert(data.message);
        }
        
        async function openGripper() {
            updateStatus('BUSY - Opening...');
            const res = await fetch('/api/open');
            const data = await res.json();
            updateStatus('READY');
            alert(data.message);
        }
        
        async function closeGripper() {
            updateStatus('BUSY - Closing...');
            const res = await fetch('/api/close');
            const data = await res.json();
            updateStatus('READY');
            alert(data.message);
        }
        
        async function pickRed() {
            updateStatus('BUSY - Detecting RED orientation...');
            // Get current orientation from camera
            const orientRes = await fetch('/api/get_orientation');
            const orientData = await orientRes.json();
            const orientation = orientData.orientation;
            
            updateStatus(`BUSY - Picking RED (orientation: ${orientation.toFixed(1)}°)...`);
            const res = await fetch(`/api/pick_red?orientation=${orientation}`);
            const data = await res.json();
            updateStatus('READY');
            alert(data.message);
        }
        
        async function pickBlue() {
            updateStatus('BUSY - Detecting BLUE orientation...');
            const orientRes = await fetch('/api/get_orientation');
            const orientData = await orientRes.json();
            const orientation = orientData.orientation;
            
            updateStatus(`BUSY - Picking BLUE (orientation: ${orientation.toFixed(1)}°)...`);
            const res = await fetch(`/api/pick_blue?orientation=${orientation}`);
            const data = await res.json();
            updateStatus('READY');
            alert(data.message);
        }
        
        // Auto-refresh orientation display
        setInterval(async () => {
            try {
                const res = await fetch('/api/get_orientation');
                const data = await res.json();
                if (data.orientation !== null) {
                    const statusDiv = document.getElementById('status');
                    if (!statusDiv.innerHTML.includes('BUSY')) {
                        statusDiv.innerHTML = `Robot: READY | Orientation: ${data.orientation.toFixed(1)}° | Color: ${data.color || 'none'}`;
                    }
                }
            } catch(e) {}
        }, 500);
    </script>
</body>
</html>
'''

# ==============================================================
# FLASK ROUTES
# ==============================================================
@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/home')
def api_home():
    success = go_home()
    return jsonify({'message': 'At home position' if success else 'Failed'})

@app.route('/api/open')
def api_open():
    success = open_gripper()
    return jsonify({'message': 'Gripper opened' if success else 'Failed'})

@app.route('/api/close')
def api_close():
    success = close_gripper()
    return jsonify({'message': 'Gripper closed' if success else 'Failed'})

@app.route('/api/get_orientation')
def api_get_orientation():
    """Get current detected object orientation"""
    ret, frame = cap.read()
    if ret:
        detected, _ = detect_objects_with_orientation(frame)
        if detected:
            best = detected[0]
            return jsonify({
                'orientation': best['orientation'],
                'color': best['color'],
                'area': best['area']
            })
    return jsonify({'orientation': None, 'color': None})

@app.route('/api/pick_red')
def api_pick_red():
    orientation = float(request.args.get('orientation', 0))
    success = pick_and_place('red', orientation)
    return jsonify({'message': f'RED pick and place complete (orientation: {orientation:.1f}°)' if success else 'Failed'})

@app.route('/api/pick_blue')
def api_pick_blue():
    orientation = float(request.args.get('orientation', 0))
    success = pick_and_place('blue', orientation)
    return jsonify({'message': f'BLUE pick and place complete (orientation: {orientation:.1f}°)' if success else 'Failed'})

# Add request import
from flask import request

# ==============================================================
# MAIN
# ==============================================================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("  MYCOBOT 280 - COMPLETE SYSTEM")
    print("  With Orientation Detection & Visual Markers")
    print("="*60)
    
    # Initialize robot
    print("\nInitializing robot...")
    go_home()
    open_gripper()
    print("✓ Robot ready")
    
    print("\n" + "="*60)
    print("🌐 OPEN BROWSER: http://localhost:5000")
    print("="*60)
    print("\nFeatures:")
    print("  ✅ White square = pick position marker")
    print("  ✅ Yellow line = detected object orientation")
    print("  ✅ Green dots = cube corners")
    print("  ✅ Automatic gripper adjustment for orientation")
    print("  ✅ RED → RIGHT | BLUE → LEFT")
    print("\nPress Ctrl+C to stop\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
EOF

python3 complete_system_with_orientation.py