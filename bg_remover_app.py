#!/usr/bin/env python3
"""
Background Remover & Image Upscaler GUI Application
Aplikasi desktop untuk menghapus background gambar dan upscale 2x dengan batch processing
Author: AI Assistant
Version: 1.0.0
"""

import sys
import os
import time
import traceback
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Tuple, Union
import json
import threading
from queue import Queue
import logging

# Core dependencies
import numpy as np
from PIL import Image
import cv2

# GUI dependencies
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTableWidget, QTableWidgetItem, QTextEdit,
    QFileDialog, QProgressBar, QCheckBox, QSlider, QGroupBox,
    QSplitter, QHeaderView, QMessageBox, QComboBox, QSpinBox,
    QLineEdit, QAbstractItemView
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QMimeData, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont

# Background removal and upscaling
try:
    import rembg
    from rembg import remove, new_session
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("Warning: rembg not installed. Install with: pip install rembg")

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnxruntime not installed. Install with: pip install onnxruntime")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageProcessor:
    """Core image processing functions"""
    
    @staticmethod
    def detect_device() -> str:
        """Detect available processing device"""
        if ONNX_AVAILABLE:
            providers = ort.get_available_providers()
            if 'CUDAExecutionProvider' in providers:
                return 'cuda'
            elif 'DmlExecutionProvider' in providers:
                return 'dml'
        return 'cpu'
    
    @staticmethod
    def remove_background(image: Image.Image, smooth_edges: bool = True) -> Image.Image:
        """Remove background from image"""
        if not REMBG_AVAILABLE:
            raise RuntimeError("rembg library not installed")
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Remove background
        try:
            # Use u2net model for better quality
            session = new_session('u2net')
            output = remove(img_array, session=session)
        except:
            # Fallback to default model
            output = remove(img_array)
        
        # Convert back to PIL Image
        result = Image.fromarray(output, 'RGBA')
        
        # Smooth edges if requested
        if smooth_edges:
            result = ImageProcessor.refine_alpha_edges(result)
        
        return result
    
    @staticmethod
    def refine_alpha_edges(image: Image.Image, feather_radius: int = 2) -> Image.Image:
        """Refine alpha channel edges for smoother results"""
        if image.mode != 'RGBA':
            return image
        
        # Convert to numpy
        img_array = np.array(image)
        alpha = img_array[:, :, 3]
        
        # Apply gaussian blur to alpha channel
        if feather_radius > 0:
            alpha_blurred = cv2.GaussianBlur(alpha, (feather_radius*2+1, feather_radius*2+1), 0)
            img_array[:, :, 3] = alpha_blurred
        
        return Image.fromarray(img_array, 'RGBA')
    
    @staticmethod
    def upscale_2x(image: Image.Image, method: str = 'lanczos') -> Image.Image:
        """Upscale image by 2x"""
        width, height = image.size
        new_size = (width * 2, height * 2)
        
        # Use high-quality resampling
        if method == 'lanczos':
            return image.resize(new_size, Image.Resampling.LANCZOS)
        elif method == 'cubic':
            # Convert to numpy for cv2 processing
            img_array = np.array(image)
            upscaled = cv2.resize(img_array, new_size, interpolation=cv2.INTER_CUBIC)
            
            # Preserve alpha channel if present
            if image.mode == 'RGBA':
                return Image.fromarray(upscaled, 'RGBA')
            else:
                return Image.fromarray(upscaled)
        else:
            return image.resize(new_size, Image.Resampling.LANCZOS)
    
    @staticmethod
    def add_white_background(image: Image.Image) -> Image.Image:
        """Add white background to transparent image"""
        if image.mode != 'RGBA':
            return image
        
        # Create white background
        white_bg = Image.new('RGBA', image.size, (255, 255, 255, 255))
        # Composite image over white background
        white_bg.paste(image, (0, 0), image)
        # Convert to RGB
        return white_bg.convert('RGB')


class ProcessingThread(QThread):
    """Thread for processing images"""
    
    # Signals
    progress = Signal(int)  # Overall progress
    file_progress = Signal(str, str, int)  # filename, status, percentage
    log_message = Signal(str)
    finished = Signal()
    error = Signal(str)
    
    def __init__(self):
        super().__init__()
        self.files = []
        self.output_dir = ""
        self.settings = {}
        self.is_running = True
        self.device = ImageProcessor.detect_device()
    
    def setup(self, files: List[str], output_dir: str, settings: dict):
        """Setup processing parameters"""
        self.files = files
        self.output_dir = output_dir
        self.settings = settings
    
    def stop(self):
        """Stop processing"""
        self.is_running = False
    
    def run(self):
        """Main processing loop"""
        total_files = len(self.files)
        
        if total_files == 0:
            self.log_message.emit("No files to process")
            return
        
        # Create output directory if needed
        output_path = Path(self.output_dir)
        if not output_path.exists():
            output_path.mkdir(parents=True, exist_ok=True)
        
        # Create log file
        log_file = output_path / f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        self.log_message.emit(f"Starting processing of {total_files} files...")
        self.log_message.emit(f"Output directory: {output_path}")
        self.log_message.emit(f"Device: {self.device.upper()}")
        self.log_message.emit("-" * 50)
        
        # Process each file
        for idx, file_path in enumerate(self.files):
            if not self.is_running:
                self.log_message.emit("Processing stopped by user")
                break
            
            try:
                file_name = Path(file_path).name
                self.file_progress.emit(file_name, "Processing...", 0)
                
                start_time = time.time()
                
                # Load image
                self.log_message.emit(f"[{idx+1}/{total_files}] Processing: {file_name}")
                image = Image.open(file_path)
                
                if image.mode not in ['RGB', 'RGBA']:
                    image = image.convert('RGB')
                
                self.file_progress.emit(file_name, "Removing background...", 25)
                
                # Remove background
                if self.settings.get('remove_bg', True):
                    image_nobg = ImageProcessor.remove_background(
                        image, 
                        smooth_edges=self.settings.get('smooth_edges', True)
                    )
                else:
                    image_nobg = image.convert('RGBA')
                
                self.file_progress.emit(file_name, "Saving...", 50)
                
                # Generate output filename
                base_name = Path(file_path).stem
                
                # Save transparent version
                if self.settings.get('save_transparent', True):
                    output_name = f"{base_name}_nobg.png"
                    if self.settings.get('upscale', True):
                        self.file_progress.emit(file_name, "Upscaling...", 60)
                        image_nobg = ImageProcessor.upscale_2x(image_nobg)
                        output_name = f"{base_name}_nobg_2x.png"
                    
                    output_file = output_path / output_name
                    # Check if file exists and add counter if needed
                    counter = 1
                    while output_file.exists():
                        output_name = f"{base_name}_nobg_2x_{counter}.png" if self.settings.get('upscale', True) else f"{base_name}_nobg_{counter}.png"
                        output_file = output_path / output_name
                        counter += 1
                    
                    image_nobg.save(output_file, 'PNG', optimize=True)
                    self.log_message.emit(f"  ✓ Saved: {output_name}")
                
                # Save white background version
                if self.settings.get('save_white_bg', False):
                    self.file_progress.emit(file_name, "Creating white BG version...", 75)
                    image_white = ImageProcessor.add_white_background(image_nobg)
                    
                    if self.settings.get('upscale', True) and not self.settings.get('save_transparent', True):
                        image_white = ImageProcessor.upscale_2x(image_white)
                    
                    jpg_quality = self.settings.get('jpg_quality', 95)
                    output_name_jpg = f"{base_name}_nobg_white_2x.jpg" if self.settings.get('upscale', True) else f"{base_name}_nobg_white.jpg"
                    output_file_jpg = output_path / output_name_jpg
                    
                    # Check if file exists and add counter if needed
                    counter = 1
                    while output_file_jpg.exists():
                        output_name_jpg = f"{base_name}_nobg_white_2x_{counter}.jpg" if self.settings.get('upscale', True) else f"{base_name}_nobg_white_{counter}.jpg"
                        output_file_jpg = output_path / output_name_jpg
                        counter += 1
                    
                    image_white.save(output_file_jpg, 'JPEG', quality=jpg_quality, optimize=True)
                    self.log_message.emit(f"  ✓ Saved: {output_name_jpg}")
                
                # Calculate processing time
                elapsed = time.time() - start_time
                self.log_message.emit(f"  ✓ Completed in {elapsed:.2f} seconds")
                
                self.file_progress.emit(file_name, "Completed", 100)
                
                # Write to log file
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {file_name} - Success ({elapsed:.2f}s)\n")
                
            except Exception as e:
                error_msg = f"Error processing {file_name}: {str(e)}"
                self.log_message.emit(f"  ✗ {error_msg}")
                self.file_progress.emit(file_name, "Failed", 0)
                
                # Write error to log file
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {file_name} - Error: {str(e)}\n")
            
            # Update overall progress
            progress_percent = int(((idx + 1) / total_files) * 100)
            self.progress.emit(progress_percent)
        
        self.log_message.emit("-" * 50)
        self.log_message.emit("Processing completed!")
        self.log_message.emit(f"Log saved to: {log_file}")
        self.finished.emit()


class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.processing_thread = None
        self.init_ui()
        self.check_dependencies()
    
    def init_ui(self):
        """Initialize user interface"""
        self.setWindowTitle("Background Remover & Image Upscaler")
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        
        # Top section - File management
        top_section = self.create_file_section()
        main_layout.addWidget(top_section)
        
        # Middle section - Settings
        settings_section = self.create_settings_section()
        main_layout.addWidget(settings_section)
        
        # Bottom section - Progress and logs
        bottom_splitter = QSplitter(Qt.Vertical)
        
        # File table
        self.file_table = QTableWidget()
        self.file_table.setColumnCount(5)
        self.file_table.setHorizontalHeaderLabels(['File Name', 'Path', 'Status', 'Size', 'Progress'])
        self.file_table.horizontalHeader().setStretchLastSection(True)
        self.file_table.setAlternatingRowColors(True)
        self.file_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        bottom_splitter.addWidget(self.file_table)
        
        # Log panel
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        self.log_text.setFont(QFont("Consolas", 9))
        bottom_splitter.addWidget(self.log_text)
        
        main_layout.addWidget(bottom_splitter)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        main_layout.addWidget(self.progress_bar)
        
        # Control buttons
        control_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("Start Processing")
        self.start_btn.clicked.connect(self.start_processing)
        self.start_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 8px; }")
        control_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("QPushButton { background-color: #f44336; color: white; font-weight: bold; padding: 8px; }")
        control_layout.addWidget(self.stop_btn)
        
        self.clear_log_btn = QPushButton("Clear Log")
        self.clear_log_btn.clicked.connect(self.clear_log)
        control_layout.addWidget(self.clear_log_btn)
        
        self.clear_completed_btn = QPushButton("Clear Completed")
        self.clear_completed_btn.clicked.connect(self.clear_completed)
        control_layout.addWidget(self.clear_completed_btn)
        
        control_layout.addStretch()
        
        self.status_label = QLabel("Ready")
        control_layout.addWidget(self.status_label)
        
        main_layout.addLayout(control_layout)
        
        # Enable drag and drop
        self.setAcceptDrops(True)
    
    def create_file_section(self) -> QGroupBox:
        """Create file management section"""
        group = QGroupBox("Files")
        layout = QVBoxLayout()
        
        # File buttons
        btn_layout = QHBoxLayout()
        
        self.add_files_btn = QPushButton("Add Files")
        self.add_files_btn.clicked.connect(self.add_files)
        btn_layout.addWidget(self.add_files_btn)
        
        self.add_folder_btn = QPushButton("Add Folder")
        self.add_folder_btn.clicked.connect(self.add_folder)
        btn_layout.addWidget(self.add_folder_btn)
        
        self.clear_files_btn = QPushButton("Clear All")
        self.clear_files_btn.clicked.connect(self.clear_files)
        btn_layout.addWidget(self.clear_files_btn)
        
        btn_layout.addStretch()
        
        self.recursive_check = QCheckBox("Include subfolders")
        btn_layout.addWidget(self.recursive_check)
        
        layout.addLayout(btn_layout)
        
        # Output folder
        output_layout = QHBoxLayout()
        output_layout.addWidget(QLabel("Output Folder:"))
        
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setText(str(Path.home() / "Downloads" / f"processed_{datetime.now().strftime('%Y%m%d')}"))
        output_layout.addWidget(self.output_path_edit)
        
        self.browse_output_btn = QPushButton("Browse")
        self.browse_output_btn.clicked.connect(self.browse_output)
        output_layout.addWidget(self.browse_output_btn)
        
        layout.addLayout(output_layout)
        
        group.setLayout(layout)
        return group
    
    def create_settings_section(self) -> QGroupBox:
        """Create settings section"""
        group = QGroupBox("Settings")
        layout = QHBoxLayout()
        
        # Processing options
        proc_layout = QVBoxLayout()
        proc_layout.addWidget(QLabel("Processing Options:"))
        
        self.remove_bg_check = QCheckBox("Remove Background")
        self.remove_bg_check.setChecked(True)
        proc_layout.addWidget(self.remove_bg_check)
        
        self.smooth_edges_check = QCheckBox("Smooth Edges (Matting)")
        self.smooth_edges_check.setChecked(True)
        proc_layout.addWidget(self.smooth_edges_check)
        
        self.upscale_check = QCheckBox("Upscale 2x")
        self.upscale_check.setChecked(True)
        proc_layout.addWidget(self.upscale_check)
        
        layout.addLayout(proc_layout)
        
        # Output options
        out_layout = QVBoxLayout()
        out_layout.addWidget(QLabel("Output Options:"))
        
        self.save_transparent_check = QCheckBox("Save Transparent PNG")
        self.save_transparent_check.setChecked(True)
        out_layout.addWidget(self.save_transparent_check)
        
        self.save_white_bg_check = QCheckBox("Save with White Background")
        self.save_white_bg_check.setChecked(False)
        out_layout.addWidget(self.save_white_bg_check)
        
        # JPG Quality
        quality_layout = QHBoxLayout()
        quality_layout.addWidget(QLabel("JPG Quality:"))
        
        self.quality_slider = QSlider(Qt.Horizontal)
        self.quality_slider.setRange(80, 100)
        self.quality_slider.setValue(95)
        self.quality_slider.setTickPosition(QSlider.TicksBelow)
        self.quality_slider.setTickInterval(5)
        quality_layout.addWidget(self.quality_slider)
        
        self.quality_label = QLabel("95")
        self.quality_slider.valueChanged.connect(lambda v: self.quality_label.setText(str(v)))
        quality_layout.addWidget(self.quality_label)
        
        out_layout.addLayout(quality_layout)
        
        layout.addLayout(out_layout)
        
        layout.addStretch()
        
        group.setLayout(layout)
        return group
    
    def check_dependencies(self):
        """Check if required dependencies are installed"""
        missing = []
        
        if not REMBG_AVAILABLE:
            missing.append("rembg")
        
        if not ONNX_AVAILABLE:
            missing.append("onnxruntime")
        
        if missing:
            msg = f"Missing dependencies: {', '.join(missing)}\n\n"
            msg += "Install with:\n"
            msg += f"pip install {' '.join(missing)}"
            
            QMessageBox.warning(self, "Missing Dependencies", msg)
            self.log_text.append(f"Warning: Missing dependencies - {', '.join(missing)}")
        
        # Log device info
        device = ImageProcessor.detect_device()
        self.log_text.append(f"Device detected: {device.upper()}")
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    
    def dropEvent(self, event: QDropEvent):
        """Handle drop event"""
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                self.add_file_to_table(file_path)
    
    def add_files(self):
        """Add files via dialog"""
        files, _ = QFileDialog.getOpenFileNames(
            self, 
            "Select Images", 
            "", 
            "Image Files (*.jpg *.jpeg *.png)"
        )
        
        for file_path in files:
            self.add_file_to_table(file_path)
    
    def add_folder(self):
        """Add folder via dialog"""
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        
        if folder:
            path = Path(folder)
            
            if self.recursive_check.isChecked():
                # Recursive search
                patterns = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
                for pattern in patterns:
                    for file_path in path.rglob(pattern):
                        self.add_file_to_table(str(file_path))
            else:
                # Non-recursive search
                patterns = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
                for pattern in patterns:
                    for file_path in path.glob(pattern):
                        self.add_file_to_table(str(file_path))
    
    def add_file_to_table(self, file_path: str):
        """Add file to the table"""
        # Check if file already in table
        for row in range(self.file_table.rowCount()):
            if self.file_table.item(row, 1).text() == file_path:
                return
        
        # Add new row
        row_position = self.file_table.rowCount()
        self.file_table.insertRow(row_position)
        
        # File name
        file_name = Path(file_path).name
        self.file_table.setItem(row_position, 0, QTableWidgetItem(file_name))
        
        # File path
        self.file_table.setItem(row_position, 1, QTableWidgetItem(file_path))
        
        # Status
        self.file_table.setItem(row_position, 2, QTableWidgetItem("Pending"))
        
        # File size
        try:
            size = os.path.getsize(file_path)
            size_str = f"{size / 1024:.1f} KB" if size < 1024*1024 else f"{size / (1024*1024):.1f} MB"
            self.file_table.setItem(row_position, 3, QTableWidgetItem(size_str))
        except:
            self.file_table.setItem(row_position, 3, QTableWidgetItem("N/A"))
        
        # Progress
        self.file_table.setItem(row_position, 4, QTableWidgetItem("0%"))
    
    def clear_files(self):
        """Clear all files from table"""
        self.file_table.setRowCount(0)
    
    def clear_completed(self):
        """Clear completed files from table"""
        rows_to_remove = []
        for row in range(self.file_table.rowCount()):
            status = self.file_table.item(row, 2).text()
            if status == "Completed":
                rows_to_remove.append(row)
        
        # Remove rows in reverse order
        for row in reversed(rows_to_remove):
            self.file_table.removeRow(row)
    
    def browse_output(self):
        """Browse for output folder"""
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_path_edit.setText(folder)
    
    def clear_log(self):
        """Clear log text"""
        self.log_text.clear()
    
    def get_settings(self) -> dict:
        """Get current settings"""
        return {
            'remove_bg': self.remove_bg_check.isChecked(),
            'smooth_edges': self.smooth_edges_check.isChecked(),
            'upscale': self.upscale_check.isChecked(),
            'save_transparent': self.save_transparent_check.isChecked(),
            'save_white_bg': self.save_white_bg_check.isChecked(),
            'jpg_quality': self.quality_slider.value()
        }
    
    def start_processing(self):
        """Start processing images"""
        # Check if files added
        if self.file_table.rowCount() == 0:
            QMessageBox.warning(self, "No Files", "Please add images to process")
            return
        
        # Check dependencies
        if not REMBG_AVAILABLE:
            QMessageBox.critical(self, "Missing Dependency", "rembg library is required. Install with: pip install rembg")
            return
        
        # Get file list
        files = []
        for row in range(self.file_table.rowCount()):
            file_path = self.file_table.item(row, 1).text()
            files.append(file_path)
            # Reset status
            self.file_table.item(row, 2).setText("Pending")
            self.file_table.item(row, 4).setText("0%")
        
        # Get output directory
        output_dir = self.output_path_edit.text()
        
        # Get settings
        settings = self.get_settings()
        
        # Create and start processing thread
        self.processing_thread = ProcessingThread()
        self.processing_thread.setup(files, output_dir, settings)
        
        # Connect signals
        self.processing_thread.progress.connect(self.update_progress)
        self.processing_thread.file_progress.connect(self.update_file_progress)
        self.processing_thread.log_message.connect(self.add_log_message)
        self.processing_thread.finished.connect(self.processing_finished)
        self.processing_thread.error.connect(self.processing_error)
        
        # Update UI
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Processing...")
        self.progress_bar.setValue(0)
        
        # Start thread
        self.processing_thread.start()
    
    def stop_processing(self):
        """Stop processing"""
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.stop()
            self.add_log_message("Stopping processing...")
    
    def update_progress(self, value: int):
        """Update overall progress"""
        self.progress_bar.setValue(value)
    
    def update_file_progress(self, file_name: str, status: str, progress: int):
        """Update file progress in table"""
        for row in range(self.file_table.rowCount()):
            if self.file_table.item(row, 0).text() == file_name:
                self.file_table.item(row, 2).setText(status)
                self.file_table.item(row, 4).setText(f"{progress}%")
                break
    
    def add_log_message(self, message: str):
        """Add message to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        # Auto-scroll to bottom
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def processing_finished(self):
        """Handle processing finished"""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Ready")
        self.progress_bar.setValue(100)
        
        QMessageBox.information(self, "Complete", "Processing completed!")
    
    def processing_error(self, error_msg: str):
        """Handle processing error"""
        self.add_log_message(f"ERROR: {error_msg}")
        QMessageBox.critical(self, "Error", error_msg)
    
    def closeEvent(self, event):
        """Handle window close event"""
        if self.processing_thread and self.processing_thread.isRunning():
            reply = QMessageBox.question(
                self, 
                "Confirm Exit", 
                "Processing is still running. Do you want to stop and exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.processing_thread.stop()
                self.processing_thread.wait()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName("Background Remover & Upscaler")
    app.setStyle('Fusion')
    
    # Set application icon if available
    try:
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon())
    except:
        pass
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Run application
    sys.exit(app.exec())


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════╗
    ║     Background Remover & Image Upscaler v1.0.0      ║
    ╠══════════════════════════════════════════════════════╣
    ║  Features:                                           ║
    ║  • Remove background with AI (rembg)                ║
    ║  • Upscale images 2x with high quality              ║
    ║  • Batch processing support                         ║
    ║  • Drag & drop interface                            ║
    ║  • Multiple output formats (PNG/JPG)                ║
    ╚══════════════════════════════════════════════════════╝
    """)
    
    # Check Python version
    if sys.version_info < (3, 9):
        print("Error: Python 3.9+ is required")
        sys.exit(1)
    
    # Print dependency status
    print("Checking dependencies...")
    deps = {
        'PySide6': False,
        'PIL': False,
        'numpy': False,
        'opencv-python': False,
        'rembg': False,
        'onnxruntime': False
    }
    
    try:
        import PySide6
        deps['PySide6'] = True
    except ImportError:
        pass
    
    try:
        import PIL
        deps['PIL'] = True
    except ImportError:
        pass
    
    try:
        import numpy
        deps['numpy'] = True
    except ImportError:
        pass
    
    try:
        import cv2
        deps['opencv-python'] = True
    except ImportError:
        pass
    
    deps['rembg'] = REMBG_AVAILABLE
    deps['onnxruntime'] = ONNX_AVAILABLE
    
    print("\nDependency Status:")
    for dep, installed in deps.items():
        status = "✓ Installed" if installed else "✗ Not installed"
        print(f"  {dep}: {status}")
    
    missing = [dep for dep, installed in deps.items() if not installed]
    if missing:
        print(f"\nTo install missing dependencies, run:")
        print(f"pip install {' '.join(missing)}")
        print("\nNote: The application will run but some features may be limited.")
    
    print("\nStarting application...")
    print("-" * 60)
    
    main()