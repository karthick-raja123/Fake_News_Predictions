"""
Rule-Based Fake News Detection
Senior AI Engineer Implementation

Provides heuristic rules that complement ML models:
- Red flag keywords (conspiracy, sensationalism, etc.)
- Credibility signals (citations, sources, etc.)
- Linguistic patterns (ALL CAPS, excessive exclamation marks)
- Temporal signals (outdated claims, timing mismatches)

Rules contribute max 30% to final ensemble decision.
Applied only when ML confidence < 0.6 (uncertain predictions).
Adjusts probability, doesn't override models.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class RuleDetectionResult:
    """Result from rule-based detection"""
    fake_score: float  # 0-1, higher = more likely fake
    real_score: float  # 0-1, higher = more likely real
    triggered_rules: List[str]  # Which rules fired
    confidence: float  # 0-1, confidence in rule prediction
    explanation: str  # Human-readable explanation


class RuleBasedFakeNewsDetector:
    """
    Rule-based detection using domain knowledge
    
    Philosophy:
    - Rules capture obvious patterns
    - Complement ML models (catch what they miss)
    - Max influence: 30% (don't override ML)
    - Only used when ML models uncertain (conf < 0.6)
    
    Advantage over pure ML:
    - Interpretable (can explain each rule)
    - Fast (no neural network)
    - Works on any text (no training required)
    - Catches obvious red flags
    
    Limitation:
    - Can't learn complex patterns
    - Needs manual rule definition
    - Can create false positives (triggering on legitimate irony)
    """
    
    def __init__(self):
        """Initialize rule-based detector"""
        
        # Red flag keywords for fake news
        self.fake_keywords = {
            "conspiracy": 3.0,
            "coverup": 3.0,
            "shadow government": 3.0,
            "deep state": 2.5,
            "new world order": 3.0,
            "illuminati": 3.0,
            "reptilians": 3.0,
            "chemtrails": 3.0,
            "big pharma suppressing": 2.5,
            "useless mainstream media": 2.0,
            "they don't want you to know": 2.5,
            "leaked documents prove": 2.0,
            "big tech censoring": 2.0,
            "government experiment": 2.5,
            "hidden camera": 1.5,
            "shocking discovery": 1.5,
            "incredible results": 1.5,
            "you won't believe": 1.5,
            "doctors hate this": 1.5,
            "cure they don't want": 2.0,
            "banned by facebook": 1.5,
            "banned by google": 1.5,
            "shadow organization": 2.5,
            "secret agenda": 2.0,
            "final redpill": 2.0,
            "wake up sheeple": 2.0,
            "only real truth": 1.5,
        }
        
        # Credibility signals (suggest real news)
        self.credibility_keywords = {
            "according to": 1.5,
            "peer reviewed": 2.5,
            "study shows": 1.5,
            "researchers found": 1.5,
            "scientific evidence": 2.0,
            "university of": 1.5,
            "published in": 1.5,
            "verified by": 1.5,
            "fact check": 2.0,
            "based on data": 1.5,
            "statistically significant": 2.0,
            "double blind study": 2.0,
            "clinical trial": 1.5,
            "associated press": 2.5,
            "reuters": 2.5,
            "bbc news": 2.0,
            "new york times": 2.0,
            "washington post": 2.0,
            "official statement": 1.5,
            "government agency": 1.5,
        }
        
        # Patterns that suggest fake
        self.fake_patterns = [
            (r"[\!\?]{4,}", "Excessive punctuation", 1.5),  # !!!!, ????
            (r"\b[A-Z\s]{10,}\b", "ALL CAPS words", 1.0),
            (r"\b(MUST|GOD|EVIL|EXPOSED|TRUTH|HOAX|FAKE|SCAM|SCANDAL)\b", "All-caps red flags", 1.5),
            (r"(?:click here|tap here|watch below|swipe up)\b", "Engagement bait", 1.5),
            (r"(?:this will shock|you'll be shocked|shocking truth|shocking moment)\b", "Sensationalism", 1.0),
            (r"(?:top (?:10|5|3|reasons|ways|secrets))", "Clickbait listicle", 1.0),
        ]
        
        # Patterns that suggest credibility (real)
        self.credibility_patterns = [
            (r"\d+(?:\.\d+)?%", "Percentage data", 1.0),
            (r"\$\d+(?:,\d{3})?(?:\.\d{2})?", "Specific monetary values", 1.0),
            (r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d+,?\s+\d{4}", "Full date", 1.5),
            (r"[A-Z]{2,}", "Acronyms/proper nouns", 0.5),
            (r"[\(].*?[\)]", "Parenthetical explanations", 0.5),
        ]
    
    def _calculate_keyword_score(
        self,
        text: str,
        keywords: Dict[str, float],
    ) -> float:
        """
        Calculate score based on keyword presence
        
        Args:
            text: Input text (lowercase)
            keywords: Dict of {keyword: weight}
            
        Returns:
            Score (higher = more matching)
        """
        score = 0.0
        text_lower = text.lower()
        
        for keyword, weight in keywords.items():
            # Count occurrences (up to 3 times per keyword)
            count = min(text_lower.count(keyword), 3)
            score += weight * count
        
        # Normalize by text length (avoid penalizing long texts)
        text_length = len(text_lower.split())
        if text_length > 0:
            score = score / (text_length / 100.0)
        
        return score
    
    def _calculate_pattern_score(
        self,
        text: str,
        patterns: List[Tuple[str, str, float]],
    ) -> Tuple[float, List[str]]:
        """
        Calculate score based on pattern matching
        
        Args:
            text: Input text
            patterns: List of (regex, description, weight) tuples
            
        Returns:
            score: Combined pattern score
            triggered: List of triggered pattern descriptions
        """
        score = 0.0
        triggered = []
        
        for pattern, description, weight in patterns:
            matches = re.findall(pattern, text)
            if matches:
                # Weight by number of matches (max 3)
                count = min(len(matches), 3)
                score += weight * count
                triggered.append(f"{description} (x{count})")
        
        return score, triggered
    
    def detect(self, text: str) -> RuleDetectionResult:
        """
        Apply rules to detect fake news
        
        Args:
            text: Input text to analyze
            
        Returns:
            RuleDetectionResult with scores and triggered rules
        """
        fake_keyword_score = self._calculate_keyword_score(text, self.fake_keywords)
        real_keyword_score = self._calculate_keyword_score(text, self.credibility_keywords)
        
        fake_pattern_score, fake_patterns = self._calculate_pattern_score(
            text,
            self.fake_patterns,
        )
        real_pattern_score, real_patterns = self._calculate_pattern_score(
            text,
            self.credibility_patterns,
        )
        
        # Combine scores
        total_fake_score = fake_keyword_score + fake_pattern_score
        total_real_score = real_keyword_score + real_pattern_score
        
        # Normalize to 0-1 range (sigmoid-like)
        # Formula: score / (score + 5) gives nice 0-1 range
        fake_normalized = total_fake_score / (total_fake_score + total_real_score + 5)
        real_normalized = total_real_score / (total_fake_score + total_real_score + 5)
        
        # Collect triggered rules
        triggered_rules = []
        if fake_pattern_score > 0:
            triggered_rules.extend([f"Fake pattern: {p}" for p in fake_patterns])
        if real_pattern_score > 0:
            triggered_rules.extend([f"Credibility: {p}" for p in real_patterns])
        if fake_keyword_score > 2:
            triggered_rules.append(f"Suspicious keywords (score={fake_keyword_score:.1f})")
        if real_keyword_score > 2:
            triggered_rules.append(f"Credibility keywords (score={real_keyword_score:.1f})")
        
        # Build explanation
        if not triggered_rules:
            explanation = "No rules triggered. Text appears neutral."
        else:
            explanation = "Rules detected: " + "; ".join(triggered_rules[:3])
        
        # Confidence based on how many rules agree
        num_triggered = len(triggered_rules)
        confidence = min(num_triggered / 5.0, 1.0)  # Max 1.0 at 5+ rules
        
        return RuleDetectionResult(
            fake_score=fake_normalized,
            real_score=real_normalized,
            triggered_rules=triggered_rules[:5],  # Top 5 rules
            confidence=confidence,
            explanation=explanation,
        )


def integrate_rules_into_ensemble(
    ensemble_prediction: int,  # 0=FAKE, 1=REAL
    ensemble_probability: float,  # P(FAKE)
    ensemble_confidence: float,  # max(P(FAKE), P(REAL))
    rule_result: RuleDetectionResult,
    rule_max_influence: float = 0.30,
) -> Tuple[int, float, float]:
    """
    Integrate rule-based detection into ensemble prediction
    
    Args:
        ensemble_prediction: 0 (FAKE) or 1 (REAL)
        ensemble_probability: Probability of FAKE (0-1)
        ensemble_confidence: Model confidence in prediction (0-1)
        rule_result: RuleDetectionResult from rule detector
        rule_max_influence: Max influence of rules (default 30%)
        
    Returns:
        adjusted_prediction: 0 (FAKE) or 1 (REAL)
        adjusted_probability: Adjusted P(FAKE)
        adjusted_confidence: Adjusted confidence
        
    Logic:
    1. Only apply rules when ensemble_confidence < 0.6 (uncertain)
    2. Rules can shift probability by up to rule_max_influence
    3. Rules don't override strong predictions
    """
    
    # If model is confident, keep it
    if ensemble_confidence >= 0.6:
        return ensemble_prediction, ensemble_probability, ensemble_confidence
    
    # Apply rules only when uncertain
    if rule_result.confidence < 0.1:
        # Rules have low confidence, stick with ensemble
        return ensemble_prediction, ensemble_probability, ensemble_confidence
    
    # Calculate rule probability
    # rule_result.fake_score is 0-1, higher means more fake
    rule_prob_fake = rule_result.fake_score
    
    # Blend ensemble and rules
    # Rules have max_influence (e.g., 30%) of final decision
    blended_prob = (
        (1 - rule_max_influence) * ensemble_probability +
        rule_max_influence * rule_prob_fake
    )
    
    # Make decision
    adjusted_prediction = 0 if blended_prob > 0.5 else 1
    
    # Adjust confidence (blend of model and rule confidence)
    adjusted_confidence = (
        (1 - rule_max_influence) * ensemble_confidence +
        rule_max_influence * rule_result.confidence
    )
    
    return adjusted_prediction, blended_prob, adjusted_confidence


def main():
    """Example usage of rule-based detection"""
    
    detector = RuleBasedFakeNewsDetector()
    
    # Test cases
    test_cases = [
        "New study from Harvard shows vaccines are 95% effective",
        "SHOCKING! Government secretly implanting microchips in vaccines!!!",
        "Scientists discover new antibiotic resistant to superbugs",
        "They don't want you to know about this SECRET CURE for cancer",
        "FDA approves new drug after clinical trials",
    ]
    
    print("\n" + "="*70)
    print("RULE-BASED FAKE NEWS DETECTION")
    print("="*70)
    
    for text in test_cases:
        result = detector.detect(text)
        
        print(f"\nText: {text[:60]}...")
        print(f"  Fake Score:      {result.fake_score:.3f}")
        print(f"  Real Score:      {result.real_score:.3f}")
        print(f"  Confidence:      {result.confidence:.2%}")
        print(f"  Explanation:     {result.explanation}")
        
        if result.triggered_rules:
            print(f"  Top Rules:")
            for rule in result.triggered_rules[:3]:
                print(f"    - {rule}")
    
    # Example: Integration with ensemble
    print("\n" + "="*70)
    print("INTEGRATION WITH ENSEMBLE")
    print("="*70)
    
    # Simulate uncertain ensemble prediction
    ensemble_pred = 0  # FAKE
    ensemble_prob = 0.55  # Slightly confident
    ensemble_conf = 0.52  # LOW confidence
    
    text = "Government hiding vaccine truth from people"
    rule_result = detector.detect(text)
    
    adj_pred, adj_prob, adj_conf = integrate_rules_into_ensemble(
        ensemble_pred,
        ensemble_prob,
        ensemble_conf,
        rule_result,
        rule_max_influence=0.30,
    )
    
    print(f"\nOriginal Ensemble:")
    print(f"  Prediction:  {'FAKE' if ensemble_pred == 0 else 'REAL'}")
    print(f"  Probability: {ensemble_prob:.3f}")
    print(f"  Confidence:  {ensemble_conf:.2%}")
    
    print(f"\nRule Detection:")
    print(f"  Fake Score:  {rule_result.fake_score:.3f}")
    print(f"  Confidence:  {rule_result.confidence:.2%}")
    
    print(f"\nAfter Rule Integration:")
    print(f"  Prediction:  {'FAKE' if adj_pred == 0 else 'REAL'}")
    print(f"  Probability: {adj_prob:.3f}")
    print(f"  Confidence:  {adj_conf:.2%}")


if __name__ == "__main__":
    main()
