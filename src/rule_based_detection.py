"""
Rule-based fake news pattern detection.

Complements ML model with explicit pattern detection:
- "miracle cure", "government hiding", "shocking truth", etc.
- Adjusts confidence based on detected patterns
- Increases fake probability when indicators found
- Fully interpretable and adjustable
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class PatternType(Enum):
    """Types of fake news patterns."""
    MEDICAL_MIRACLE = "medical_miracle"
    GOVERNMENT_CONSPIRACY = "government_conspiracy"
    HIDDEN_TRUTH = "hidden_truth"
    EMOTIONAL_EXTREME = "emotional_extreme"
    CLICKBAIT = "clickbait"
    UNSUBSTANTIATED_CLAIM = "unsubstantiated_claim"


@dataclass
class DetectedPattern:
    """A detected pattern and its strength."""
    pattern_type: PatternType
    keyword: str
    strength: float  # 0.0 to 1.0
    match_text: str


@dataclass
class RuleBasedResult:
    """Result from rule-based detection."""
    detected_patterns: list[DetectedPattern]
    total_strength: float  # 0.0 to 1.0 (how strongly fake news patterns present)
    confidence_boost: float  # Amount to boost fake probability
    summary: str


class FakeNewsPatternDetector:
    """Detect explicit fake news patterns and indicators."""
    
    # Pattern definitions - each tuple is (pattern, pattern_type, base_weight)
    PATTERNS = {
        PatternType.MEDICAL_MIRACLE: [
            (r"miracle\s+(?:cure|drug|treatment|medicine|solution)", 0.9),
            (r"cure[sd]?\s+(?:cancer|disease|diabetes|alzheimer|autism)", 0.85),
            (r"(?:guaranteed|100%|proven)\s+(?:cure|heal|treatment|solution)", 0.8),
            (r"doctor[s]?\s+(?:hate|fear|hide|don't want|suppressed)", 0.75),
            (r"pharmaceutical\s+(?:companies|industry|corporations)\s+(?:hiding|suppressing)", 0.8),
            (r"(?:big pharma|FDA)\s+(?:hiding|suppressing|banning)\s+\w+\s+(?:cure|treatment)", 0.8),
        ],
        PatternType.GOVERNMENT_CONSPIRACY: [
            (r"government\s+(?:hiding|covering up|suppressing|concealing)\s+\w+", 0.85),
            (r"(?:they|government|elite|establishment)\s+(?:don't want|won't let)\s+you\s+know", 0.8),
            (r"(?:official|mainstream)\s+(?:media|narrative|science)\s+(?:lies|wrong|hiding)", 0.7),
            (r"(?:deep state|shadow government|illuminati|new world order)", 0.85),
            (r"(?:banned|illegal|suppressed|censored)\s+(?:information|truth|video|documentary)", 0.75),
            (r"what\s+(?:they|government)\s+don't want you to know", 0.8),
        ],
        PatternType.HIDDEN_TRUTH: [
            (r"(?:shocking|secret|hidden|forbidden|suppressed)\s+(?:truth|revelation|fact)", 0.8),
            (r"(?:they|media|establishment)\s+(?:don't|won't)\s+(?:want|let)\s+you\s+know", 0.75),
            (r"exposed[!:]*\s*\w+", 0.65),
            (r"(?:exclusive|breaking|leaked)\s+(?:information|footage|photos|video)", 0.65),
            (r"(?:real|actual|true)\s+(?:story|truth|facts)\s+(?:revealed|exposed|discovered)", 0.65),
        ],
        PatternType.EMOTIONAL_EXTREME: [
            (r"(?:shocking|unbelievable|incredible|disgusting|horrifying|disturbing)", 0.6),
            (r"(?:all\s+)?(?:celebrities|politicians|stars)\s+(?:admit|confess|reveal|exposed)", 0.7),
            (r"(?:you|we)\s+(?:won't|can't|shouldn't)\s+(?:believe|see|hear|imagine)", 0.65),
            (r"(?:shocking|disturbing)\s+(?:photo|image|video|footage|moment)", 0.65),
            (r"(?:will\s+)?shock\s+you|you'll\s+be\s+(?:shocked|amazed|surprised)", 0.6),
        ],
        PatternType.CLICKBAIT: [
            (r"doctor[s]?\s+(?:hate|fear|warn|don't want)", 0.7),
            (r"(?:one|this)\s+(?:trick|secret|weird|simple)\s+(?:doctors|scientists)\s+(?:don't want|hate|fear)", 0.8),
            (r"(?:you'll|you're|you\s+(?:won't|should|must))\s+(?:be|be\s+)\s+(?:shocked|amazed|surprised)", 0.65),
            (r"number(?:\s+\d+)?\s+(?:trick|secret|tip)\s+doctors|experts\s+(?:don't want|hate)", 0.8),
            (r"celebrities\s+(?:don't|won't)\s+(?:want|admit)\s+you\s+(?:know|see)", 0.65),
        ],
        PatternType.UNSUBSTANTIATED_CLAIM: [
            # Lower credibility signal phrases
            (r"(?:according to\s+)?(?:some\s+)?(?:sources|experts|reports|claims)\s+(?:say|state|claim)", 0.45),
            (r"(?:allegedly|reportedly|supposedly|claim[s]?)\s+(?:to\s+)?(?:cure|treat|cause)", 0.5),
            (r"(?:may|might|could|seems to)\s+(?:cause|treat|cure|help|prevent)\s+\w+", 0.4),
            (r"(?:anonymous\s+)?(?:source|sources)\s+(?:say|claim|allege)", 0.55),
            (r"(?:expert[s]?|doctor[s]?|scientist[s]?)\s+(?:say|claim|suggest)\s+(?:that\s+)?", 0.35),
            (r"(?:study|research|studies)\s+(?:suggest|show|indicate|claim)\s+", 0.35),
            (r"(?:unnamed|unidentified)\s+(?:source|sources|expert[s]?)", 0.6),
        ],
    }
    
    # Credibility markers - phrases that indicate weak sourcing
    CREDIBILITY_MARKERS = {
        "unnamed sources": 0.55,
        "anonymous sources": 0.55,
        "experts say": 0.4,
        "sources claim": 0.45,
        "some say": 0.45,
        "allegedly": 0.5,
        "reportedly": 0.45,
        "supposedly": 0.45,
    }
    
    # Negation words that can reduce pattern strength
    NEGATIONS = {"not", "no", "don't", "doesn't", "didn't", "won't", "can't", "shouldn't"}
    
    # Explicit negation phrases (FIX 1: Negation Handling)
    NEGATION_PHRASES = {
        "false claim": 0.2,
        "widely disputed": 0.3,
        "debunked": 0.2,
        "false narrative": 0.2,
        "misleading claim": 0.25,
        "not true": 0.2,
        "actually": 0.3,  # Often precedes truth vs. falsehood
    }
    
    def __init__(self, case_sensitive: bool = False):
        """Initialize detector."""
        self.case_sensitive = case_sensitive
        self.compiled_patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> dict[PatternType, list[tuple[re.Pattern, float]]]:
        """Compile regex patterns for efficiency."""
        compiled = {}
        
        flags = 0 if self.case_sensitive else re.IGNORECASE
        
        for pattern_type, patterns in self.PATTERNS.items():
            compiled[pattern_type] = [
                (re.compile(pattern, flags), weight)
                for pattern, weight in patterns
            ]
        
        return compiled
    
    def detect(self, text: str) -> RuleBasedResult:
        """
        Detect fake news patterns in text.
        
        Returns:
            RuleBasedResult with detected patterns and confidence boost
        """
        if not text or not text.strip():
            return RuleBasedResult(
                detected_patterns=[],
                total_strength=0.0,
                confidence_boost=0.0,
                summary="No text to analyze",
            )
        
        detected_patterns: list[DetectedPattern] = []
        
        # Scan for each pattern type
        for pattern_type, compiled_patterns in self.compiled_patterns.items():
            for regex, base_weight in compiled_patterns:
                matches = list(regex.finditer(text))
                
                for match in matches:
                    # Check for negation near match
                    context_start = max(0, match.start() - 50)
                    context_end = min(len(text), match.end() + 50)
                    context = text[context_start:context_end].lower()
                    
                    has_negation = any(neg in context for neg in self.NEGATIONS)
                    
                    # Reduce strength if negated
                    strength = base_weight * (0.3 if has_negation else 1.0)
                    
                    detected_patterns.append(
                        DetectedPattern(
                            pattern_type=pattern_type,
                            keyword=match.group(0),
                            strength=strength,
                            match_text=match.group(0),
                        )
                    )
        
        # Also check for credibility markers (weak sourcing indicators)
        text_lower = text.lower()
        for marker, marker_strength in self.CREDIBILITY_MARKERS.items():
            if marker in text_lower:
                detected_patterns.append(
                    DetectedPattern(
                        pattern_type=PatternType.UNSUBSTANTIATED_CLAIM,
                        keyword=marker,
                        strength=marker_strength,
                        match_text=marker,
                    )
                )
        
        # ===== FIX 1: Check for explicit negation phrases =====
        # These reduce the strength of nearby patterns
        for negation_phrase, reduction_factor in self.NEGATION_PHRASES.items():
            if negation_phrase in text_lower:
                # For each detected pattern within 100 chars of negation phrase
                negation_pos = text_lower.find(negation_phrase)
                for pattern in detected_patterns:
                    if abs(text_lower.find(pattern.keyword) - negation_pos) < 100:
                        pattern.strength *= reduction_factor
        
        # Calculate total strength (avoid double-counting similar patterns)
        if detected_patterns:
            # Sort by strength, deduplicate similar patterns
            detected_patterns.sort(key=lambda x: x.strength, reverse=True)
            
            # Use diminishing returns for multiple patterns
            # 1st pattern: 100%, 2nd: 80%, 3rd: 60%, etc.
            total_strength = 0.0
            for idx, pattern in enumerate(detected_patterns[:10]):  # Max 10 patterns
                diminishment = 1.0 - (idx * 0.1)
                total_strength += pattern.strength * diminishment
            
            total_strength = min(1.0, total_strength / len(detected_patterns[:10]))
        else:
            total_strength = 0.0
        
        # Calculate confidence boost
        # Strength of 0.7+ → boost fake probability by 0.2-0.4
        # Strength of 0.5-0.7 → boost by 0.1-0.2
        # Strength < 0.5 → minimal boost
        if total_strength >= 0.7:
            confidence_boost = 0.3 + (total_strength - 0.7) * 0.5  # 0.3-0.4
        elif total_strength >= 0.5:
            confidence_boost = 0.1 + (total_strength - 0.5) * 1.0  # 0.1-0.2
        else:
            confidence_boost = total_strength * 0.1  # 0-0.1
        
        # Generate summary
        if detected_patterns:
            top_patterns = detected_patterns[:3]
            pattern_names = [p.pattern_type.value for p in top_patterns]
            summary = f"Detected {len(detected_patterns)} pattern(s): {', '.join(pattern_names)}"
        else:
            summary = "No fake news patterns detected"
        
        return RuleBasedResult(
            detected_patterns=detected_patterns,
            total_strength=total_strength,
            confidence_boost=confidence_boost,
            summary=summary,
        )
    
    def get_pattern_summary(self, result: RuleBasedResult) -> str:
        """Get human-readable summary of detected patterns."""
        if not result.detected_patterns:
            return "No patterns detected"
        
        by_type: dict[PatternType, list[DetectedPattern]] = {}
        for pattern in result.detected_patterns:
            if pattern.pattern_type not in by_type:
                by_type[pattern.pattern_type] = []
            by_type[pattern.pattern_type].append(pattern)
        
        summary_parts = []
        for pattern_type, patterns in sorted(by_type.items()):
            example = patterns[0].keyword[:50]
            count = len(patterns)
            summary_parts.append(f"{pattern_type.value} ({count}x, e.g., '{example}')")
        
        return " | ".join(summary_parts)


def adjust_prediction_with_rules(
    original_fake_prob: float,
    original_real_prob: float,
    rule_result: RuleBasedResult,
    rule_weight: float = 0.3,
) -> tuple[float, float]:
    """
    Adjust model prediction probabilities based on rule-based detection.
    
    Uses a tiered approach:
    - Pattern strength >= 0.7: Strong override toward fake (more aggressive)
    - Pattern strength 0.5-0.7: Moderate boost toward fake
    - Pattern strength < 0.5: Gentle boost toward fake
    - No patterns: No adjustment
    
    Args:
        original_fake_prob: Original model probability for fake (0-1)
        original_real_prob: Original model probability for real (0-1)
        rule_result: Result from rule-based pattern detection
        rule_weight: How much to weight rule-based signal (0-1)
                    0.0 = ignore rules, 1.0 = fully trust rules
    
    Returns:
        Adjusted (fake_prob, real_prob) tuple
    """
    if rule_result.total_strength <= 0.0:
        return original_fake_prob, original_real_prob
    
    pattern_strength = rule_result.total_strength
    
    # Tiered adjustment based on pattern strength
    if pattern_strength >= 0.7:
        # Strong fake news signals detected - very aggressive override
        # Blend: 85% rule-based, 15% model
        rule_signal_fake = 0.95  # Nearly certain fake signal
        blend_weight = 0.85 * rule_weight
    elif pattern_strength >= 0.5:
        # Moderate signals - strong blend
        # Blend: 70% rule-based, 30% model
        rule_signal_fake = 0.85
        blend_weight = 0.7 * rule_weight
    else:
        # Weak signals - moderate boost
        # Blend: 50% rule-based, 50% model
        rule_signal_fake = 0.75
        blend_weight = 0.5 * rule_weight
    
    # Blend model prediction with rule-based signal
    adjusted_fake = (
        (1 - blend_weight) * original_fake_prob +
        blend_weight * rule_signal_fake
    )
    adjusted_real = 1.0 - adjusted_fake
    
    # Clip to valid probabilities
    adjusted_fake = min(1.0, max(0.0, adjusted_fake))
    adjusted_real = min(1.0, max(0.0, adjusted_real))
    
    # Normalize to ensure they sum to 1.0
    total = adjusted_fake + adjusted_real
    if total > 0:
        adjusted_fake /= total
        adjusted_real /= total
    
    return adjusted_fake, adjusted_real


def demonstrate_rule_detection():
    """Demonstrate rule-based pattern detection."""
    print("\n" + "=" * 90)
    print("RULE-BASED PATTERN DETECTION DEMONSTRATION".center(90))
    print("=" * 90)
    
    detector = FakeNewsPatternDetector()
    
    test_cases = [
        {
            "text": "BREAKING: Scientists discover MIRACLE cure for cancer!",
            "expect": "HIGH fake signals",
        },
        {
            "text": "New study shows exercise improves cardiovascular health",
            "expect": "LOW fake signals",
        },
        {
            "text": "Government hiding the secret truth about health treatment",
            "expect": "MEDIUM-HIGH fake signals",
        },
        {
            "text": "Doctors hate this new health discovery revealed today",
            "expect": "MEDIUM fake signals",
        },
        {
            "text": "Research suggests that diet is NOT a miracle cure",
            "expect": "LOW signals (negation reduces strength)",
        },
    ]
    
    for test in test_cases:
        print(f"\n{'─' * 90}")
        print(f"Text: {test['text']}")
        print(f"Expected: {test['expect']}")
        
        result = detector.detect(test['text'])
        
        print(f"\nDetected {len(result.detected_patterns)} pattern(s):")
        print(f"  Total strength: {result.total_strength:.2%}")
        print(f"  Confidence boost: {result.confidence_boost:.2%}")
        print(f"  Summary: {result.summary}")
        
        if result.detected_patterns:
            print(f"\n  Top patterns:")
            for pattern in result.detected_patterns[:3]:
                print(f"    • {pattern.pattern_type.value:30s} (strength: {pattern.strength:.2%}) - '{pattern.keyword}'")


if __name__ == "__main__":
    demonstrate_rule_detection()
