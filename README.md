✍️ Handwritten Digit Recognition (MNIST CNN)

A web-based application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.
Users can draw a digit on a canvas, and the model predicts the digit along with confidence scores.

🚀 Features
🎨 Draw digits directly in the browser
🤖 CNN-based prediction
📊 Confidence score for each digit (0–9)
⚡ Fast real-time inference
🧹 Clear canvas functionality
🌐 Simple Flask web interface
🧠 Model Details
Dataset: MNIST
Model Type: Convolutional Neural Network (CNN)
Framework: TensorFlow / Keras
Input: 28 × 28 grayscale image
Output: Probability distribution (digits 0–9)


📁 Project Structure
.
├── model/
│   └── mnist_cnn.h5        # Trained model
│
├── templates/
│   └── index.html          # Frontend UI
│
├── app.py                  # Flask backend
├── train_model.py          # Model training script
├── requirements.txt        # Dependencies
└── README.md               # Documentation


⚙️ Installation & Setup
1. Clone Repository
git clone https://github.com/your-username/handwritten-digit-recognition.git
cd handwritten-digit-recognition
2. Create Virtual Environment (Recommended)
python -m venv venv
Activate:
Windows
venv\Scripts\activate
Mac/Linux
source venv/bin/activate
3. Install Dependencies
pip install -r requirements.txt
▶️ Run the Application
python app.py

Open in browser:

http://127.0.0.1:5000/
🏋️ Train the Model (Optional)
python train_model.py
This will generate:
model/mnist_cnn.h5


🔄 How It Works
User draws a digit on the canvas
Image is captured and preprocessed:
Converted to grayscale
Resized to 28×28
Normalized
Image is sent to Flask backend
CNN model predicts digit probabilities
Result is displayed with confidence scores


🛠️ Tech Stack
Frontend: HTML, CSS, JavaScript
Backend: Flask (Python)
ML Framework: TensorFlow / Keras
Dataset: MNIST


📊 Example Output
Predicted Digit: 2
Confidence: 85.25%

🤝 Contributing

Contributions are welcome! Feel free to fork the repo and improve the project.

📜 License

This project is licensed under the MIT License.

🙌 Acknowledgements
MNIST Dataset
TensorFlow / Keras
Flask Framework