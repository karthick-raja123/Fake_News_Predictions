import streamlit as st
import sys
sys.path.insert(0, '.')

from src.prediction import HybridFakeNewsPredictor, PredictionConfig

st.set_page_config(page_title="Fake News Detector", layout="wide")

# Header
st.title("Fake News Detection System")
st.markdown("AI-based classification using DistilBERT, TF-IDF, and credibility analysis")


# Input Section
st.subheader("Input Text")

text = st.text_area(
    "Enter news content to analyze:",
    height=150,
    placeholder="Paste news article or headline here..."
)

# Analyze Button
if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter some text to analyze")
    else:
        with st.spinner("Analyzing..."):
            try:
                # Initialize predictor
                config = PredictionConfig()
                predictor = HybridFakeNewsPredictor(config)
                
                # Get prediction
                result = predictor.predict(text)
                
                # Extract key metrics
                prediction = result.get("prediction", 0)
                confidence = result.get("confidence", 0)
                label = "FAKE" if prediction == 0 else "REAL"
                
                fake_prob = result.get("probabilities", {}).get("Fake", 0) * 100
                
                # Prediction Result
                st.subheader("Prediction Result")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Prediction", label)
                
                with col2:
                    st.metric("Fake Probability", f"{fake_prob:.2f}%")
                
                # ===== QUALITY CHECK 1: Critical Failure Detection =====
                if "miracle cure" in text.lower() and label == "REAL":
                    st.error("Critical Failure: Model misclassified obvious fake news")
                
                # ===== QUALITY CHECK 2: Model Confidence Warning =====
                confidence_value = confidence / 100 if confidence > 1 else confidence
                if confidence_value < 0.6:
                    st.warning(f"Low confidence prediction ({confidence_value*100:.1f}%). Result may not be reliable.")
                
                # Component Analysis
                st.subheader("Model Component Analysis")
                
                comp = result.get("component_probabilities", {})
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    tfidf_fake = comp.get("baseline", {}).get("Fake", 0) * 100
                    st.metric("TF-IDF Score", f"{tfidf_fake:.2f}%")
                
                with col2:
                    bert_fake = comp.get("transformer", {}).get("Fake", 0) * 100
                    st.metric("DistilBERT Score", f"{bert_fake:.2f}%")
                
                with col3:
                    hybrid_fake = comp.get("hybrid_signal", {}).get("Fake", 0) * 100
                    st.metric("Hybrid Signal", f"{hybrid_fake:.2f}%")
                
                # ===== QUALITY CHECK 3: Component Dominance Check =====
                if bert_fake < 10:
                    st.warning("Transformer model contribution is very low. Check training.")
                
                # Credibility Assessment
                st.subheader("Credibility Assessment")
                
                cred = result.get("credibility_scoring", {})
                
                if cred.get("enabled"):
                    credibility_score = cred.get("overall_credibility", 0) * 100
                    interpretation = cred.get("interpretation", "No explanation available")
                    
                    st.write(f"Score: {credibility_score:.2f}%")
                    st.info(interpretation)
                
                # Pattern Detection
                st.subheader("Pattern Detection")
                
                rules = result.get("rule_based", {})
                patterns_detected = rules.get("patterns_detected", 0)
                
                if patterns_detected > 0:
                    st.warning(f"{patterns_detected} suspicious pattern(s) detected")
                    # Display top patterns (FIX 4: Fixed pattern display)
                    top_patterns = rules.get("top_patterns", [])
                    if top_patterns:
                        for pattern in top_patterns:
                            st.write(f"  • {pattern['type']}: '{pattern['keyword']}' (strength: {pattern['strength']:.2f})")
                    # Display summary
                    summary = rules.get("summary", "")
                    if summary:
                        st.write(f"  Summary: {summary}")
                else:
                    st.success("No suspicious patterns detected")
                
                # Technical Details
                with st.expander("Technical Debug Info"):
                    st.json(result)
                    
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")
                st.info("Make sure the prediction model is properly configured.")
