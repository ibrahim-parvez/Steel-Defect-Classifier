# This is a small GUI that lets you drag and drop an image of a steel surface, or click to browse for one, and it will tell you which of the 6 defect classes it belongs to. It uses the model we trained in the Jupyter notebook, so make sure you run that notebook first to create the 'steel_defect_model.pth' file before running this app.
# Code for the Final Project is in the jupyter notebook
import sys
import os
from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QFileDialog, QMessageBox
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# Define the model architecture
class OptimizedCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(OptimizedCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.dropout = nn.Dropout(0.25) 
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1) 
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x) 
        return x

# Custom QLabel to handle drag-and-drop and click events
class DropZoneLabel(QLabel):
    def __init__(self, parent_app):
        super().__init__()
        self.parent_app = parent_app
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("\n\nDrag and Drop Image Here\n\nor\n\nClick to Browse\n\n")
        
        # UI styling for the drop zone
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #aaaaaa;
                border-radius: 10px;
                background-color: #f8f9fa;
                font-size: 16px;
                color: #555555;
            }
            QLabel:hover {
                background-color: #e2e6ea;
            }
        """)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self.parent_app.process_image(file_path)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            file_path, _ = QFileDialog.getOpenFileName(
                self, 
                "Select Steel Image", 
                "", 
                "Images (*.png *.jpg *.jpeg *.bmp)"
            )
            if file_path:
                self.parent_app.process_image(file_path)

# Main Application Window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Steel Defect Classifier")
        self.setFixedSize(500, 600)
        self.setStyleSheet("background-color: #ffffff;")

        self.device = torch.device("cpu")
        self.model = OptimizedCNN(num_classes=6)
        self.classes = ['Crazing', 'Inclusion', 'Patches', 'Pitted Surface', 'Rolled-in Scale', 'Scratches']

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.init_ui()
        self.load_model()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(20)

        title_label = QLabel("NEU-DET Defect Classifier")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("font-size: 22px; font-weight: bold; color: #333333;")
        layout.addWidget(title_label)

        self.drop_zone = DropZoneLabel(self)
        self.drop_zone.setFixedSize(440, 350)
        layout.addWidget(self.drop_zone)

        self.result_label = QLabel("Prediction: --")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #0056b3;")
        layout.addWidget(self.result_label)

    def load_model(self):
        model_path = 'Final Project/steel_defect_model.pth'
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            self.model.eval()
        else:
            QMessageBox.critical(self, "Model Not Found", f"Could not locate '{model_path}'. Please ensure it is in the same directory.")

    def process_image(self, file_path):
        try:
            # Display the selected image in the UI
            pixmap = QPixmap(file_path)
            scaled_pixmap = pixmap.scaled(
                self.drop_zone.width() - 10, 
                self.drop_zone.height() - 10, 
                Qt.AspectRatioMode.KeepAspectRatio, 
                Qt.TransformationMode.SmoothTransformation
            )
            self.drop_zone.setPixmap(scaled_pixmap)

            # Process image and run inference
            pil_image = Image.open(file_path).convert('RGB')
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(input_tensor)
                _, predicted_idx = torch.max(output, 1)
                predicted_class = self.classes[predicted_idx.item()]

            self.result_label.setText(f"Prediction: {predicted_class}")

        except Exception as e:
            QMessageBox.warning(self, "Error Processing Image", f"An error occurred:\n{str(e)}")
            self.drop_zone.clear()
            self.drop_zone.setText("\n\nDrag and Drop Image Here\n\nor\n\nClick to Browse\n\n")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())