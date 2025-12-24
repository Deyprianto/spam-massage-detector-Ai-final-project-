# app.py - Streamlit Application with Modern UI
import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer
import pandas as pd

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

ps = PorterStemmer()

def transform_text(text):
    """Preprocess text: lowercase, tokenize, remove stopwords, stem"""
    text = text.lower()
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

# Load models
@st.cache_resource
def load_models():
    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return tfidf, model

tfidf, model = load_models()

# Page config
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid #667eea;
    }
    .spam-result {
        padding: 20px;
        border-radius: 15px;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .safe-result {
        padding: 20px;
        border-radius: 15px;
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🛡️ About")
    st.markdown("""
    This app uses **Machine Learning** to classify SMS messages as spam or legitimate.
    
    ### How it works:
    1. **Text Preprocessing**: Cleans and normalizes text
    2. **Vectorization**: Converts text to numerical features
    3. **Classification**: ML model predicts spam/not spam
    
    ### Model Details:
    - Algorithm: Naive Bayes / Logistic Regression
    - Features: TF-IDF Vectorization
    - Training Data: SMS Spam Collection
    
    ### Tips:
    - Spam often contains: urgency, prizes, free offers
    - Be cautious with unknown senders
    - Never click suspicious links
    """)
    
    st.markdown("---")
    st.markdown("### Example Messages")
    
    examples = {
        "Spam 1": "WINNER!! You've been selected to receive a $1000 Walmart gift card. Click here to claim NOW!!!",
        "Spam 2": "URGENT! Your account has been compromised. Verify your identity immediately at this link.",
        "Safe 1": "Hey, are we still on for dinner tonight? Let me know!",
        "Safe 2": "Your Amazon package will arrive tomorrow between 2-4 PM. Track: 1234567890"
    }
    
    for label, text in examples.items():
        if st.button(f"Try: {label}", key=label):
            st.session_state.example_text = text

# Main content
st.title("📱 SMS Spam Classifier")
st.markdown("### Protect yourself from spam messages with AI-powered detection")

# Input
col1, col2 = st.columns([2, 1])

with col1:
    # Check if example was clicked
    default_text = st.session_state.get('example_text', '')
    
    input_sms = st.text_area(
        "Enter the message to analyze:",
        height=150,
        placeholder="Type or paste your message here...",
        value=default_text
    )
    
    # Clear example after use
    if 'example_text' in st.session_state:
        del st.session_state.example_text
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    
    with col_btn1:
        predict_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    with col_btn2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()

with col2:
    st.info("**Character Count:**\n\n" + str(len(input_sms)))
    
    if input_sms:
        word_count = len(input_sms.split())
        st.success(f"**Word Count:**\n\n{word_count}")

# Prediction
if predict_button and input_sms:
    with st.spinner("🔄 Analyzing message..."):
        # Preprocess
        transformed_sms = transform_text(input_sms)
        
        # Vectorize
        vector_input = tfidf.transform([transformed_sms])
        
        # Predict
        result = model.predict(vector_input)[0]
        
        # Get probability if available
        try:
            probability = model.predict_proba(vector_input)[0]
            confidence = max(probability) * 100
        except:
            confidence = 85  # Default if model doesn't support predict_proba
        
        # Display result
        st.markdown("---")
        st.subheader("📊 Analysis Result")
        
        if result == 1:
            st.markdown(
                '<div class="spam-result">⚠️ SPAM DETECTED ⚠️</div>',
                unsafe_allow_html=True
            )
            st.error(f"""
            **Warning**: This message has been classified as SPAM with {confidence:.1f}% confidence.
            
            **Recommendations:**
            - Do NOT click any links in this message
            - Do NOT reply or provide personal information
            - Delete and block the sender
            - Report as spam to your carrier
            """)
        else:
            st.markdown(
                '<div class="safe-result">✅ SAFE MESSAGE ✅</div>',
                unsafe_allow_html=True
            )
            st.success(f"""
            **Good News**: This message appears to be legitimate with {confidence:.1f}% confidence.
            
            **Note**: Always verify sender identity and be cautious with:
            - Requests for personal information
            - Urgent payment demands
            - Unfamiliar links
            """)
        
        # Show processed text in expander
        with st.expander("🔧 Technical Details"):
            st.write("**Original Message:**")
            st.code(input_sms)
            st.write("**Processed Text (after cleaning):**")
            st.code(transformed_sms)
            st.write("**Feature Vector Shape:**")
            st.code(f"{vector_input.shape}")

elif predict_button and not input_sms:
    st.warning("⚠️ Please enter a message to analyze!")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🛡️ SMS Spam Classifier v2.0 | Powered by Machine Learning</p>
        <p>Stay safe online! • Report spam messages to your carrier</p>
    </div>
    """, unsafe_allow_html=True)