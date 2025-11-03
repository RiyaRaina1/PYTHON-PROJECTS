import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
import time
from datetime import datetime
import os

class TrafficCamera:
    def __init__(self):
        self.cap = None
        self.is_running = False
        self.previous_frame = None
        
        # Try to load vehicle cascade, use alternative if not available
        self.vehicle_cascade = self.load_vehicle_cascade()
        
    def load_vehicle_cascade(self):
        """Load vehicle cascade with fallback options"""
        cascade_paths = [
            cv2.data.haarcascades + 'haarcascade_car.xml',
            cv2.data.haarcascades + 'haarcascade_vehicle.xml',
            'haarcascade_car.xml'  # Local file
        ]
        
        for cascade_path in cascade_paths:
            if os.path.exists(cascade_path):
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    print(f"✅ Loaded vehicle cascade: {cascade_path}")
                    return cascade
        
        print("⚠️  No vehicle cascade found. Using motion detection only.")
        return None
    
    def start_feed(self, source=0):
        """Start camera feed"""
        try:
            self.cap = cv2.VideoCapture(source)
            # Set camera resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # Test if camera is working
            if not self.cap.isOpened():
                print("❌ Cannot open camera")
                return False
                
            ret, test_frame = self.cap.read()
            if not ret:
                print("❌ Cannot read from camera")
                return False
                
            self.is_running = True
            print("✅ Camera feed started successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error starting camera: {e}")
            return False
    
    def stop_feed(self):
        """Stop camera feed"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Camera feed stopped")
    
    def capture_image(self, filename=None):
        """Capture and save image from camera"""
        if not self.cap or not self.is_running:
            print("❌ Camera not active")
            return None
        
        ret, frame = self.cap.read()
        if ret and frame is not None:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"traffic_capture_{timestamp}.jpg"
            
            # Convert BGR to RGB for saving
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cv2.imwrite(filename, rgb_frame)
            print(f"📸 Image saved as {filename}")
            return frame
        
        print("❌ Failed to capture image")
        return None
    
    def detect_vehicles(self, frame):
        """Simple vehicle detection using Haar cascades"""
        vehicle_count = 0
        processed_frame = frame.copy()
        
        if self.vehicle_cascade is not None and not self.vehicle_cascade.empty():
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Equalize histogram for better detection
                gray = cv2.equalizeHist(gray)
                
                vehicles = self.vehicle_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=3, 
                    minSize=(30, 30)
                )
                
                vehicle_count = len(vehicles)
                
                # Draw rectangles around detected vehicles
                for (x, y, w, h) in vehicles:
                    cv2.rectangle(processed_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(processed_frame, 'Vehicle', (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            except Exception as e:
                print(f"⚠️  Vehicle detection error: {e}")
                vehicle_count = 0
        else:
            # Fallback: use simple motion detection for vehicle count estimation
            vehicle_count = self.estimate_vehicles_by_motion(frame)
        
        return processed_frame, vehicle_count
    
    def estimate_vehicles_by_motion(self, frame):
        """Estimate vehicle count using motion detection when cascade is not available"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.previous_frame is not None:
            # Calculate frame difference
            frame_diff = cv2.absdiff(self.previous_frame, gray)
            _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            
            # Count non-zero pixels (motion)
            motion_pixels = np.sum(thresh) / 255
            
            # Simple estimation: more motion = more vehicles
            if motion_pixels > 1000:
                return min(int(motion_pixels / 500), 10)  # Max 10 vehicles
            else:
                return 0
        
        self.previous_frame = gray.copy()
        return 0
    
    def process_frame(self, frame):
        """Process frame for traffic analysis"""
        if frame is None:
            return frame
            
        # Add additional processing here if needed
        processed_frame = frame.copy()
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(processed_frame, timestamp, 
                   (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return processed_frame
    
    def get_frame(self):
        """Get current frame from camera"""
        if self.cap and self.is_running:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                try:
                    # Process frame for vehicle detection
                    processed_frame, vehicle_count = self.detect_vehicles(frame)
                    
                    # Add vehicle count to frame
                    cv2.putText(processed_frame, f'Vehicles: {vehicle_count}', 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    
                    # Add status information
                    status = "Live" if self.is_running else "Stopped"
                    cv2.putText(processed_frame, f'Status: {status}', 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    
                    return processed_frame, vehicle_count
                    
                except Exception as e:
                    print(f"❌ Error processing frame: {e}")
                    return frame, 0
        
        return None, 0


class CameraDisplay:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        
        self.camera = TrafficCamera()
        
        # Create main frame
        main_frame = tk.Frame(window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create canvas for video display
        self.canvas = tk.Canvas(main_frame, width=640, height=480, bg='black')
        self.canvas.pack(pady=10)
        
        # Add control buttons
        btn_frame = tk.Frame(main_frame)
        btn_frame.pack(pady=10)
        
        self.start_btn = tk.Button(btn_frame, text="Start Camera", command=self.start_camera)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.capture_btn = tk.Button(btn_frame, text="Capture", command=self.capture_image, state=tk.DISABLED)
        self.capture_btn.pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_frame, text="Exit", command=self.close).pack(side=tk.LEFT, padx=5)
        
        # Status label
        self.status_label = tk.Label(main_frame, text="Camera not started", fg="red")
        self.status_label.pack()
        
        self.photo = None  # Keep reference to prevent garbage collection
        self.update_id = None
        
    def start_camera(self):
        """Start camera feed"""
        if self.camera.start_feed():
            self.start_btn.config(state=tk.DISABLED)
            self.capture_btn.config(state=tk.NORMAL)
            self.status_label.config(text="Camera running", fg="green")
            self.update()
        else:
            self.status_label.config(text="Failed to start camera", fg="red")
    
    def update(self):
        """Update the camera feed"""
        if self.camera.is_running:
            frame, vehicle_count = self.camera.get_frame()
            
            if frame is not None:
                # Convert frame to PhotoImage
                self.photo = self.convert_to_photo(frame)
                self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
                
                # Update vehicle count display
                self.canvas.delete("count")
                self.canvas.create_text(320, 20, text=f"Vehicles Detected: {vehicle_count}", 
                                      fill="red", font=("Arial", 16), tags="count")
            
            # Schedule next update
            self.update_id = self.window.after(15, self.update)
        else:
            self.status_label.config(text="Camera stopped", fg="red")
    
    def convert_to_photo(self, frame):
        """Convert OpenCV frame to Tkinter PhotoImage"""
        try:
            # Resize frame to fit canvas if needed
            if frame.shape[1] > 640 or frame.shape[0] > 480:
                frame = cv2.resize(frame, (640, 480))
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(image=pil_image)
            return photo
        except Exception as e:
            print(f"Error converting frame: {e}")
            # Return a blank image
            pil_image = Image.new('RGB', (640, 480), color='black')
            return ImageTk.PhotoImage(image=pil_image)
    
    def capture_image(self):
        """Capture and save current frame"""
        if self.camera.is_running:
            self.camera.capture_image()
            self.status_label.config(text="Image captured!", fg="blue")
            # Reset status after 2 seconds
            self.window.after(2000, lambda: self.status_label.config(text="Camera running", fg="green"))
    
    def close(self):
        """Close the application safely"""
        if self.update_id:
            self.window.after_cancel(self.update_id)
        
        self.camera.stop_feed()
        self.window.destroy()


# Alternative: Simple test without GUI
def simple_camera_test():
    """Test camera without GUI"""
    camera = TrafficCamera()
    
    if camera.start_feed():
        print("Camera test started. Press 'q' to quit, 'c' to capture")
        
        while camera.is_running:
            frame, vehicle_count = camera.get_frame()
            
            if frame is not None:
                cv2.imshow('Traffic Camera Test', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    camera.capture_image()
        
        camera.stop_feed()
        cv2.destroyAllWindows()
    else:
        print("Failed to start camera for testing")


# Example usage
if __name__ == "__main__":
    print("🚦 Traffic Camera System")
    print("1. GUI Version")
    print("2. Simple Test (No GUI)")
    
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == "1":
        # Test camera functionality with GUI
        root = tk.Tk()
        app = CameraDisplay(root, "Traffic Camera Feed")
        root.mainloop()
    else:
        # Simple test without GUI
        simple_camera_test()