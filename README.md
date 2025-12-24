# 📱 Modern SMS Spam Classifier

A beautiful, AI-powered SMS spam detection application with a modern UI built using Streamlit and Machine Learning.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🌟 Features

- **Modern, Gradient UI** - Beautiful interface with smooth animations
- **Real-time Classification** - Instant spam detection
- **High Accuracy** - ML model trained on thousands of messages
- **Detailed Analysis** - View processed text and confidence scores
- **Example Messages** - Quick test with pre-loaded examples
- **Mobile Responsive** - Works perfectly on all devices

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or Download the Project**
   ```bash
   # Create a new directory
   mkdir sms-spam-classifier
   cd sms-spam-classifier
   ```

2. **Create a Virtual Environment (Recommended)**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Mac/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Required Packages**
   ```bash
   pip install streamlit pandas numpy scikit-learn nltk
   ```

4. **Download NLTK Data** (Run Python and execute)
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   ```

### 📊 Dataset Setup

You need the SMS Spam Collection dataset:

**Option 1: Download from Kaggle**
- Visit: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- Download `spam.csv`
- Place it in your project directory

**Option 2: Use UCI Repository**
- Visit: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
- Download the dataset
- Rename to `spam.csv`

The dataset should have columns: `v1` (label: ham/spam) and `v2` (message text)

### 🏋️ Training the Model

1. **Run the training script:**
   ```bash
   python train_model.py
   ```

   This will:
   - Load and preprocess the dataset
   - Train multiple ML models
   - Compare their performance
   - Save the best model as `model.pkl`
   - Save the vectorizer as `vectorizer.pkl`

2. **Expected output:**
   ```
   🚀 Starting SMS Spam Classifier Training...
   📂 Loading dataset...
   ✅ Dataset loaded: 5572 messages
   🤖 Training models...
   🏆 Best Model: Naive Bayes with 0.9713 accuracy
   ✅ Model saved as 'model.pkl'
   ✅ Vectorizer saved as 'vectorizer.pkl'
   ```

### 🎨 Running the Application

1. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser:**
   - The app will automatically open at `http://localhost:8501`
   - If not, manually navigate to the URL shown in terminal

3. **Start classifying messages!**

## 📁 Project Structure

```
sms-spam-classifier/
│
├── app.py                 # Main Streamlit application
├── train_model.py         # Model training script
├── spam.csv              # Dataset (you need to download)
├── model.pkl             # Trained model (generated)
├── vectorizer.pkl        # TF-IDF vectorizer (generated)
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 📦 requirements.txt

Create a `requirements.txt` file with:

```
streamlit==1.28.0
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
nltk==3.8.1
```

Install all at once:
```bash
pip install -r requirements.txt
```

## 🎯 How It Works

### 1. Text Preprocessing
- Convert to lowercase
- Tokenization (split into words)
- Remove punctuation
- Remove stopwords (common words like 'the', 'is')
- Stemming (reduce words to root form)

### 2. Feature Extraction
- **TF-IDF Vectorization**: Converts text into numerical features
- Creates a vocabulary of important words
- Assigns weights based on frequency and uniqueness

### 3. Classification
- **Machine Learning Models** tested:
  - Naive Bayes (best for text classification)
  - Logistic Regression
  - Random Forest
- Predicts: SPAM (1) or HAM/Safe (0)

## 🧪 Testing

Try these example messages:

**Spam Examples:**
```
WINNER!! You've been selected to receive a $1000 gift card. Click here NOW!
URGENT! Your account has been compromised. Verify immediately.
Congratulations! You won a FREE iPhone. Claim your prize today!
```

**Safe Examples:**
```
Hey, are we still on for dinner tonight?
Your Amazon package will arrive tomorrow between 2-4 PM.
Meeting rescheduled to 3 PM. See you then!
```

## 📊 Model Performance

Typical accuracy metrics:
- **Accuracy**: 96-98%
- **Precision**: 95-97% (few false positives)
- **Recall**: 94-96% (catches most spam)

## 🎨 Customization

### Change Color Scheme
Edit the CSS in `app.py`:
```python
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #YOUR_COLOR1, #YOUR_COLOR2);
    }
    </style>
    """, unsafe_allow_html=True)
```

### Adjust Model Parameters
In `train_model.py`, modify:
```python
tfidf = TfidfVectorizer(max_features=5000)  # Increase features
model = MultinomialNB(alpha=0.1)  # Change hyperparameters
```

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'streamlit'"
**Solution:** Install dependencies
```bash
pip install streamlit
```

### Issue: "FileNotFoundError: [Errno 2] No such file or directory: 'spam.csv'"
**Solution:** Download the dataset and place in project directory

### Issue: "Resource punkt not found"
**Solution:** Download NLTK data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### Issue: Model files not found
**Solution:** Run training script first
```bash
python train_model.py
```

## 🚀 Deployment

### Deploy to Streamlit Cloud (Free)

1. Push code to GitHub
2. Visit [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your repository
4. Deploy!

### Deploy to Heroku

Create `Procfile`:
```
web: sh setup.sh && streamlit run app.py
```

Create `setup.sh`:
```bash
mkdir -p ~/.streamlit/
echo "\
[server]\n\
headless = true\n\
port = $PORT\n\
enableCORS = false\n\
\n\
" > ~/.streamlit/config.toml
```

## 🔒 Security Note

This classifier is for **educational purposes**. Always:
- Verify sender identity
- Be cautious with personal information
- Report suspicious messages to your carrier
- Don't solely rely on automated classification

## 📝 License

MIT License - Feel free to use and modify!

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

## 📧 Contact

Questions? Issues? Open an issue on GitHub!

## 🙏 Acknowledgments

- Dataset: [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- Framework: [Streamlit](https://streamlit.io/)
- ML Library: [scikit-learn](https://scikit-learn.org/)

---

**Made with ❤️ and Python**

Happy Spam Hunting! 🛡️