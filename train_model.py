# train_model.py - Script to train the spam classifier model
import pandas as pd
import numpy as np
import pickle
import string
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

ps = PorterStemmer()

def transform_text(text):
    """Preprocess text"""
    text = str(text).lower()
    text = nltk.word_tokenize(text)
    
    # Keep only alphanumeric
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Remove stopwords and punctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Stemming
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)

def load_dataset():
    """Try multiple methods to load the dataset"""
    print("📂 Attempting to load dataset...")
    
    # Check if file exists
    if not os.path.exists('spam.csv'):
        print("❌ ERROR: spam.csv not found in current directory!")
        print(f"   Current directory: {os.getcwd()}")
        print("\n📥 Please download the dataset from:")
        print("   https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
        print("   or")
        print("   https://archive.ics.uci.edu/dataset/228/sms+spam+collection")
        return None
    
    # Try different loading methods
    try:
        # Method 1: Standard CSV with latin-1 encoding
        print("   Trying method 1: Standard CSV format...")
        df = pd.read_csv('spam.csv', encoding='latin-1')
        if len(df.columns) >= 2 and len(df) > 0:
            print("   ✅ Success with method 1!")
            return df
    except Exception as e:
        print(f"   ⚠️ Method 1 failed: {e}")
    
    try:
        # Method 2: Tab-separated
        print("   Trying method 2: Tab-separated format...")
        df = pd.read_csv('spam.csv', sep='\t', encoding='latin-1', header=None)
        df.columns = ['label', 'message'] + [f'extra_{i}' for i in range(len(df.columns)-2)]
        if len(df) > 0:
            print("   ✅ Success with method 2!")
            return df
    except Exception as e:
        print(f"   ⚠️ Method 2 failed: {e}")
    
    try:
        # Method 3: UTF-8 encoding
        print("   Trying method 3: UTF-8 encoding...")
        df = pd.read_csv('spam.csv', encoding='utf-8')
        if len(df) > 0:
            print("   ✅ Success with method 3!")
            return df
    except Exception as e:
        print(f"   ⚠️ Method 3 failed: {e}")
    
    try:
        # Method 4: No header
        print("   Trying method 4: No header format...")
        df = pd.read_csv('spam.csv', header=None, encoding='latin-1')
        if len(df) > 0:
            print("   ✅ Success with method 4!")
            return df
    except Exception as e:
        print(f"   ⚠️ Method 4 failed: {e}")
    
    print("❌ All methods failed. Please check your CSV file format.")
    return None

def main():
    print("🚀 Starting SMS Spam Classifier Training...")
    print("=" * 60)
    
    # Load dataset
    df = load_dataset()
    
    if df is None:
        return
    
    print(f"\n📊 Initial dataset info:")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Clean dataset - handle different formats
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']]
        df.columns = ['label', 'message']
    elif 'label' in df.columns and 'message' in df.columns:
        df = df[['label', 'message']]
    elif len(df.columns) >= 2:
        # Take first two columns
        df = df.iloc[:, :2]
        df.columns = ['label', 'message']
    else:
        print("❌ ERROR: Cannot identify label and message columns")
        return
    
    # Convert labels to binary
    label_map = {'ham': 0, 'spam': 1, 'Ham': 0, 'Spam': 1, '0': 0, '1': 1, 0: 0, 1: 1}
    df['label'] = df['label'].map(label_map)
    
    # Remove rows with missing values
    df = df.dropna()
    
    # Remove duplicates
    df = df.drop_duplicates(keep='first')
    
    print(f"\n✅ Dataset cleaned:")
    print(f"   Total messages: {len(df)}")
    print(f"   Spam: {(df['label'] == 1).sum()} ({(df['label'] == 1).sum()/len(df)*100:.1f}%)")
    print(f"   Ham: {(df['label'] == 0).sum()} ({(df['label'] == 0).sum()/len(df)*100:.1f}%)")
    
    if len(df) < 100:
        print("⚠️ WARNING: Very few samples. Results may not be reliable.")
    
    # Preprocess text
    print("\n🔧 Preprocessing text...")
    df['transformed_text'] = df['message'].apply(transform_text)
    print("   ✅ Text preprocessing complete!")
    
    # Prepare features and labels
    X = df['transformed_text']
    y = df['label']
    
    # TF-IDF Vectorization
    print("\n📊 Creating TF-IDF vectors...")
    tfidf = TfidfVectorizer(max_features=3000)
    X_tfidf = tfidf.fit_transform(X).toarray()
    print(f"   ✅ Vectorization complete! Shape: {X_tfidf.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n✅ Data split complete:")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train multiple models and compare
    print("\n🤖 Training models...")
    print("=" * 60)
    
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_accuracy = 0
    best_name = ""
    
    results = []
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Accuracy': f"{accuracy:.4f}",
            'Precision': f"{precision:.4f}",
            'Recall': f"{recall:.4f}"
        })
        
        print(f"   ✅ {name}:")
        print(f"      - Accuracy: {accuracy*100:.2f}%")
        print(f"      - Precision: {precision*100:.2f}%")
        print(f"      - Recall: {recall*100:.2f}%")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name
    
    # Display results table
    print("\n" + "=" * 60)
    print("📊 Model Comparison:")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    print(f"\n🏆 Best Model: {best_name} with {best_accuracy*100:.2f}% accuracy")
    print("=" * 60)
    
    # Save the best model and vectorizer
    print("\n💾 Saving model and vectorizer...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    print("   ✅ Model saved as 'model.pkl'")
    print("   ✅ Vectorizer saved as 'vectorizer.pkl'")
    
    # Test with example messages
    print("\n🧪 Testing with example messages...")
    print("=" * 60)
    test_messages = [
        "Congratulations! You've won a $1000 gift card. Click here to claim.",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account will be suspended. Verify now!",
        "Your package will be delivered between 2-4 PM today."
    ]
    
    for msg in test_messages:
        transformed = transform_text(msg)
        vector = tfidf.transform([transformed]).toarray()
        prediction = best_model.predict(vector)[0]
        result = "🚨 SPAM" if prediction == 1 else "✅ HAM"
        print(f"\n   Message: \"{msg[:50]}...\"")
        print(f"   Prediction: {result}")
    
    print("\n" + "=" * 60)
    print("✨ Training complete! You can now run the Streamlit app with:")
    print("   streamlit run app.py")
    print("=" * 60)

if __name__ == "__main__":
    main()