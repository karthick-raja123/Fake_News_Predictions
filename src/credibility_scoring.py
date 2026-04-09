"""Credibility scoring module for source and claim assessment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CredibilityFactors:
    """Credibility assessment factors."""
    source_credibility: float  # 0.0 to 1.0 (higher = more credible)
    claim_certainty: float     # 0.0 to 1.0 (higher = more certain/verifiable)
    evidence_quality: float    # 0.0 to 1.0 (higher = better evidence)
    source_attribution: float  # 0.0 to 1.0 (higher = clear attribution)
    overall_credibility: float # 0.0 to 1.0 (composite score)


class CredibilityScore:
    """
    Assess credibility of news content based on source attribution,
    claim certainty, and evidence quality indicators.
    
    High credibility ↔ official sources, peer-reviewed, clear attribution
    Low credibility ↔ anonymous sources, vague claims, weak evidence
    """

    # Official/credible organizations
    OFFICIAL_SOURCES = {
        # Health organizations
        r'\bWHO\b|\bWorld Health Organization\b',
        r'\bCDC\b|\bCenters for Disease Control\b',
        r'\bFDA\b|\bFood and Drug Administration\b',
        r'\bNIH\b|\bNational Institutes of Health\b',
        r'\bNASA\b|\bNational Aeronautics and Space Administration\b',
        
        # Government bodies
        r'\bEPA\b|\bEnvironmental Protection Agency\b',
        r'\bNOAA\b|\bNational Oceanic and Atmospheric Administration\b',
        r'\bUSGS\b|\bU\.?S\.?\s+Geological Survey\b',
        r'\bUS Congress\b|\bU\.?S\.?\s+Congress\b',
        r'\bWhite House\b',
        r'\bDepartment of\s+(?:Health|State|Defense|Energy|Interior)\b',
        
        # Academic/Scientific
        r'\b(?:MIT|Harvard|Stanford|Yale|Princeton|Cambridge|Oxford)\b',
        r'\bpeer-reviewed\b',
        r'\bscientific\s+(?:journal|publication|study)\b',
        r'\bjournal\s+of\b',
        r'\bUniversity\s+of\b',
    }

    # Red flags: weak attribution/unsubstantiated claims
    RED_FLAGS = {
        # Anonymous/unknown sources
        r'(?:anonymous|unnamed|unidentified)\s+(?:source|sources|expert)',
        r'(?:insider|insiders)\s+(?:claim|say|allege)',
        r'(?:sources?\s+)?(?:say|claim|allege|report)',
        r'(?:according\s+to\s+)?(?:some\s+)?(?:sources|experts)',
        
        # Vague attribution
        r'(?:they|some|many|alleged)\s+(?:sources|experts|doctors|scientists)',
        r'(?:experts\s+)?(?:say|claim|suggest)\s+(?:that\s+)?',
        r'(?:a\s+)?(?:doctor|scientist|expert)\s+(?:claims?|says|alleges)',
        
        # Unverifiable claims
        r'(?:cannot\s+be\s+)?(?:verified|confirmed|checked)',
        r'(?:allegedly|reportedly|supposedly)',
        r'(?:may|might|could|seems to|appears to)\s+(?:cause|treat|cure)',
        
        # Leaked/exclusive claims
        r'(?:leaked|secret|exclusive|classified)\s+(?:information|documents|footage)',
        r'(?:inside|insider)\s+(?:information|sources)',
    }

    # Strong credibility signals
    POSITIVE_SIGNALS = {
        # Named official sources
        r'\bWHO\b',
        r'\bCDC\b',
        r'\bFDA\b',
        r'\bNASA\b',
        r'\bNIH\b',
        r'\bEPA\b',
        
        # Peer-reviewed/scientific language
        r'\bpeer-reviewed\b',
        r'\bclinical\s+trial\b',
        r'\blog-?scale\s+stud(?:y|ies)\b',
        r'\brandomized\s+controlled\s+trial\b',
        r'\bmetaanalys|meta-?analysis\b',
        
        # Transparent attribution
        r'\baccording\s+to\s+(?:WHO|CDC|FDA|NASA|NIH|EPA)\b',
        r'(?:Doctor|Professor|Dr\.)\s+\w+\s+(?:from|at)\s+(?:\w+\s+)*(?:University|Hospital|Institute)',
        
        # Clear sourcing
        r'\bSource:\s+\w+',
        r'\bCitation:\s+\w+',
        r'\bRef(?:erence)?:\s+\w+',
    }

    def __init__(self):
        """Initialize credibility scanner."""
        # Compile patterns for efficiency
        self.official_sources_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.OFFICIAL_SOURCES
        ]
        self.red_flags_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.RED_FLAGS
        ]
        self.positive_signals_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.POSITIVE_SIGNALS
        ]

    def assess(self, text: str) -> CredibilityFactors:
        """
        Assess the credibility of a text.
        
        Returns:
            CredibilityFactors with component scores and overall credibility
        """
        text_lower = text.lower() if text else ""
        
        # 1. OFFICIAL SOURCE DETECTION (boost credibility)
        source_credibility = self._assess_source_credibility(text_lower)
        
        # 2. CLAIM CERTAINTY (assess how definitive/verifiable the claims are)
        claim_certainty = self._assess_claim_certainty(text_lower)
        
        # 3. EVIDENCE QUALITY (assess quality of evidence presented)
        evidence_quality = self._assess_evidence_quality(text_lower)
        
        # 4. SOURCE ATTRIBUTION (assess clarity of source attribution)
        source_attribution = self._assess_source_attribution(text_lower)
        
        # 5. COMPUTE OVERALL CREDIBILITY (weighted composite)
        overall_credibility = (
            source_credibility * 0.30 +      # Official sources: 30% weight
            source_attribution * 0.30 +      # Clear attribution: 30% weight
            evidence_quality * 0.25 +         # Evidence quality: 25% weight
            claim_certainty * 0.15            # Claim certainty: 15% weight
        )
        
        overall_credibility = float(np.clip(overall_credibility, 0.0, 1.0))
        
        return CredibilityFactors(
            source_credibility=float(np.clip(source_credibility, 0.0, 1.0)),
            claim_certainty=float(np.clip(claim_certainty, 0.0, 1.0)),
            evidence_quality=float(np.clip(evidence_quality, 0.0, 1.0)),
            source_attribution=float(np.clip(source_attribution, 0.0, 1.0)),
            overall_credibility=overall_credibility,
        )

    def _assess_source_credibility(self, text: str) -> float:
        """
        Score source credibility based on official organizations mentioned.
        
        High: mentions WHO, CDC, NASA, peer-reviewed sources
        Low: mentions anonymous sources, unverified claims
        """
        # Check for official sources
        official_count = sum(
            1 for p in self.official_sources_patterns
            if p.search(text)
        )
        official_boost = min(official_count * 0.25, 1.0)  # Up to 4 official sources max
        
        # Check for red flags (weak sources)
        red_flag_count = sum(
            1 for p in self.red_flags_patterns
            if p.search(text)
        )
        red_flag_penalty = min(red_flag_count * 0.15, 1.0)
        
        # Check positive signals
        positive_count = sum(
            1 for p in self.positive_signals_patterns
            if p.search(text)
        )
        positive_boost = min(positive_count * 0.15, 0.5)
        
        # Base score (neutral)
        credibility = 0.5
        credibility += official_boost
        credibility += positive_boost
        credibility -= red_flag_penalty
        
        return float(np.clip(credibility, 0.0, 1.0))

    def _assess_claim_certainty(self, text: str) -> float:
        """
        Assess how certain/definitive the claims are.
        
        High: definitive statements, clear facts
        Low: "may", "might", "allegedly", "supposedly"
        """
        uncertainty_words = [
            r'\b(?:may|might|could|seems?|appears?|suggests?|possibly|apparently)\b',
            r'\b(?:allegedly|reportedly|supposedly)\b',
            r'\b(?:unverified|unconfirmed|claimed|claimed to)\b',
            r'\b(?:no scientific\s+evidence|lacks\s+evidence)\b',
        ]
        
        uncertainty_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in uncertainty_words
        )
        
        # Each uncertainty word reduces certainty by ~0.1
        certainty_penalty = min(uncertainty_count * 0.1, 0.6)
        
        # Strong certainty signals
        certainty_signals = [
            r'\b(?:proven|demonstrated|established|confirmed|scientific evidence)\b',
            r'\b(?:is|are|was|were)\b\s+\w+',  # Definitive statements
        ]
        
        certainty_boost = sum(
            min(len(re.findall(pattern, text, re.IGNORECASE)) * 0.05, 0.2)
            for pattern in certainty_signals
        )
        
        # Base: slightly uncertain by default (many fake news use weak claims)
        certainty = 0.6
        certainty -= certainty_penalty
        certainty += certainty_boost
        
        return float(np.clip(certainty, 0.0, 1.0))

    def _assess_evidence_quality(self, text: str) -> float:
        """
        Assess quality of evidence presented.
        
        High: statistics, studies, citations, specific data
        Low: general claims, no evidence, hearsay
        """
        # Strong evidence indicators
        strong_evidence = [
            r'\b(?:study|studies|research|trial|data|statistics?)\b',
            r'\b(?:published|journal|peer-?reviewed)\b',
            r'\b(?:show|demonstrate|prove|evidence|found)\b',
            r'\d+\s*(?:%|percent|people|cases|patients)',
            r'(?:meta-?)?analysis',
            r'\d{4}-\d{2}-\d{2}',  # Dates (YYYY-MM-DD)
            r'(?:citation|source|reference):\s*\S+',
        ]
        
        strong_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in strong_evidence
        )
        strong_boost = min(strong_count * 0.1, 0.7)
        
        # Weak evidence indicators
        weak_evidence = [
            r'\b(?:claim|rumor|gossip|whisper|buzz)\b',
            r'\b(?:I\s+believe|I\s+think|in\s+my\s+opinion)\b',
            r'\b(?:they\s+say|people\s+say|some\s+say)\b',
        ]
        
        weak_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in weak_evidence
        )
        weak_penalty = min(weak_count * 0.1, 0.4)
        
        # Base: neutral
        evidence_quality = 0.5
        evidence_quality += strong_boost
        evidence_quality -= weak_penalty
        
        return float(np.clip(evidence_quality, 0.0, 1.0))

    def _assess_source_attribution(self, text: str) -> float:
        """
        Assess clarity of source attribution.
        
        High: Named sources, official organizations, clear attribution
        Low: Anonymous, "sources say", "insiders claim"
        """
        # Good attribution patterns
        good_attribution = [
            r'(?:Doctor|Dr\.?|Professor|Prof\.?)\s+\w+',
            r'(?:says?|according to|reports?)\s+(?:WHO|CDC|FDA|NASA|NIH|EPA)',
            r'(?:from|at|with)\s+(?:\w+\s+)*(?:University|Hospital|Institute|Agency)',
            r'(?:official\s+)?(?:statement|announcement|report)\s+(?:from|by)',
        ]
        
        good_attr_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in good_attribution
        )
        good_boost = min(good_attr_count * 0.2, 0.8)
        
        # FIX 3: Strong penalties for extreme fake news indicators
        strong_red_flags = [
            r'\bhiding\b',           # "Hiding cure/truth"
            r'\bsecret\b',           # "Secret remedy"
            r'\bmiracle\s+cure\b',   # "Miracle cure"
            r'\bgovernment\s+(?:hiding|covering up|suppressing)\b',
            r'\b(?:Big Pharma|Big Tech|Elites)\s+(?:hiding|suppressing)\b',
        ]
        
        strong_flag_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in strong_red_flags
        )
        # FIX 3: Each strong red flag = -0.30 credibility (very aggressive)
        strong_penalty = min(strong_flag_count * 0.30, 0.9)
        
        # Bad attribution patterns
        bad_attribution = [
            r'(?:anonymous|unnamed|unidentified)\s+(?:source|expert|insider)',
            r'(?:insider|insiders)\s+(?:claim|say)',
            r'(?:some\s+)?(?:sources|experts|people)\s+(?:say|claim)',
            r'(?:allegedly|reportedly|supposedly)',
            r'(?:cannot\s+be\s+)?(?:verified|confirmed)',
        ]
        
        bad_attr_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in bad_attribution
        )
        bad_penalty = min(bad_attr_count * 0.2, 0.8)
        
        # Base: slightly skeptical (good naming is valuable)
        attribution = 0.5
        attribution += good_boost
        attribution -= bad_penalty
        attribution -= strong_penalty  # FIX 3: Apply strong penalties
        
        return float(np.clip(attribution, 0.0, 1.0))


def integrate_credibility_into_prediction(
    prediction_proba: np.ndarray,  # [fake_prob, real_prob]
    credibility_score: float,      # 0 to 1
    credibility_weight: float = 0.15,  # 15% weight by default
) -> np.ndarray:
    """
    Integrate credibility score into prediction probabilities.
    
    Low credibility → increases fake probability
    High credibility → decreases fake probability
    
    Args:
        prediction_proba: [fake_prob, real_prob] from model
        credibility_score: 0 to 1 (higher = more credible)
        credibility_weight: 0 to 1 (weight of credibility signal)
        
    Returns:
        Adjusted [fake_prob, real_prob]
    """
    fake_prob, real_prob = prediction_proba[0], prediction_proba[1]
    
    # Credibility adjustment: low credibility increases fake probability
    # High credibility decreases fake probability
    credibility_boost_fake = (1.0 - credibility_score) * credibility_weight
    credibility_boost_real = credibility_score * credibility_weight
    
    # Apply adjustments
    adjusted_fake = fake_prob + (credibility_boost_fake * (1.0 - fake_prob))
    adjusted_real = real_prob + (credibility_boost_real * (1.0 - real_prob))
    
    # Renormalize to ensure valid probabilities
    total = adjusted_fake + adjusted_real
    if total > 0:
        adjusted_fake /= total
        adjusted_real /= total
    
    return np.array([adjusted_fake, adjusted_real])
