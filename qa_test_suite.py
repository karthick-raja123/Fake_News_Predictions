"""
Comprehensive QA test suite for fake news detection system.

Tests:
- Obvious fake news (high confidence)
- Subtle fake news (should still detect)
- Real news (should NOT flag as fake)
- Rule-based pattern detection
- Model + rules combination
"""

import json
from dataclasses import dataclass
from pathlib import Path

from src.prediction import HybridFakeNewsPredictor, PredictionConfig
from src.rule_based_detection import FakeNewsPatternDetector


@dataclass
class TestCase:
    """A single test case."""
    text: str
    expected_label: str  # "Fake" or "Real"
    category: str  # "obvious_fake", "subtle_fake", "real_news", etc.
    description: str
    min_confidence: float = 0.5  # Minimum confidence threshold


@dataclass
class TestResult:
    """Result from a single test."""
    test_case: TestCase
    predicted_label: str
    confidence: float
    rule_patterns_found: int
    passed: bool
    error: str | None = None


class QATestSuite:
    """Comprehensive QA test suite."""
    
    # Test cases for obvious fake news
    OBVIOUS_FAKE_NEWS = [
        TestCase(
            text="BREAKING: Scientists discover MIRACLE cure for cancer!",
            expected_label="Fake",
            category="obvious_fake",
            description="Clear fake: 'miracle cure' + BREAKING",
            min_confidence=0.75,
        ),
        TestCase(
            text="SHOCKING: Government hiding secret cure from public!",
            expected_label="Fake",
            category="obvious_fake",
            description="Government conspiracy + hidden truth",
            min_confidence=0.70,
        ),
        TestCase(
            text="This ONE trick doctors don't want you to know!",
            expected_label="Fake",
            category="obvious_fake",
            description="Classic clickbait fake",
            min_confidence=0.65,
        ),
        TestCase(
            text="EXCLUSIVE EXPOSED: Celebrity admits shocking truth about health!",
            expected_label="Fake",
            category="obvious_fake",
            description="Multiple fake indicators: exclusive, exposed, celebrity",
            min_confidence=0.70,
        ),
        TestCase(
            text="Pharmaceutical companies hiding 100% guaranteed cure for all diseases",
            expected_label="Fake",
            category="obvious_fake",
            description="Conspiracy + miracle cure",
            min_confidence=0.75,
        ),
    ]
    
    # Test cases for subtle fake news
    SUBTLE_FAKE_NEWS = [
        TestCase(
            text="Anonymous sources say new diet may help with weight loss claims.",
            expected_label="Fake",
            category="subtle_fake",
            description="Vague sources, unsubstantiated claims",
            min_confidence=0.50,
        ),
        TestCase(
            text="Some experts claim exercise could potentially improve your health outcomes.",
            expected_label="Fake",
            category="subtle_fake",
            description="Hedged claims (could, may, some)",
            min_confidence=0.45,
        ),
        TestCase(
            text="Doctors reportedly refuse to acknowledge new treatment benefits.",
            expected_label="Fake",
            category="subtle_fake",
            description="Doctors refusing to acknowledge (mild conspiracy)",
            min_confidence=0.55,
        ),
        TestCase(
            text="New study allegedly shows benefits of alternative medicine approach.",
            expected_label="Fake",
            category="subtle_fake",
            description="Allegedly + alternative medicine",
            min_confidence=0.50,
        ),
        TestCase(
            text="Research suggests that a new product might treat some conditions.",
            expected_label="Fake",
            category="subtle_fake",
            description="Very vague research claims",
            min_confidence=0.45,
        ),
    ]
    
    # Test cases for real news
    REAL_NEWS = [
        TestCase(
            text="New peer-reviewed study shows exercise improves cardiovascular health.",
            expected_label="Real",
            category="real_news",
            description="Legitimate: peer-reviewed study",
            min_confidence=0.50,
        ),
        TestCase(
            text="Research published in Nature confirms climate change impacts.",
            expected_label="Real",
            category="real_news",
            description="Legitimate: published in reputable journal",
            min_confidence=0.50,
        ),
        TestCase(
            text="Government agency releases report on environmental regulations.",
            expected_label="Real",
            category="real_news",
            description="Official government report (not conspiracy)",
            min_confidence=0.50,
        ),
        TestCase(
            text="Scientists conduct 10-year research on vaccine effectiveness.",
            expected_label="Real",
            category="real_news",
            description="Legitimate scientific research with timeframe",
            min_confidence=0.50,
        ),
        TestCase(
            text="University study finds correlation between sleep duration and cognition.",
            expected_label="Real",
            category="real_news",
            description="Academic study with specific finding",
            min_confidence=0.50,
        ),
        TestCase(
            text="New treatment approved by FDA after safety trials.",
            expected_label="Real",
            category="real_news",
            description="Regulated approval process",
            min_confidence=0.50,
        ),
    ]
    
    # Edge cases
    EDGE_CASES = [
        TestCase(
            text="NOT a miracle cure, doctors say.",
            expected_label="Real",
            category="edge_case",
            description="Contains 'miracle' but negated",
            min_confidence=0.50,
        ),
        TestCase(
            text="Government claims it is not hiding information.",
            expected_label="Real",
            category="edge_case",
            description="'hiding' in negated context",
            min_confidence=0.50,
        ),
        TestCase(
            text="This is not shocking or secret information.",
            expected_label="Real",
            category="edge_case",
            description="Negated emotional words",
            min_confidence=0.50,
        ),
        TestCase(
            text="Empty text handling test",
            expected_label="Real",
            category="edge_case",
            description="Edge case: minimal text",
            min_confidence=0.30,
        ),
    ]
    
    def __init__(self):
        """Initialize test suite."""
        self.predictor = HybridFakeNewsPredictor(
            PredictionConfig(
                artifacts_dir=Path(__file__).parent / "models" / "saved" / "hybrid"
            )
        )
        self.rule_detector = FakeNewsPatternDetector()
        self.results: list[TestResult] = []
    
    def run_all_tests(self) -> None:
        """Run all test cases."""
        all_tests = (
            self.OBVIOUS_FAKE_NEWS
            + self.SUBTLE_FAKE_NEWS
            + self.REAL_NEWS
            + self.EDGE_CASES
        )
        
        print("\n" + "=" * 100)
        print("RUNNING COMPREHENSIVE QA TEST SUITE".center(100))
        print("=" * 100)
        
        for idx, test_case in enumerate(all_tests, 1):
            self.run_test(test_case)
            print(f"[{idx:2d}/{len(all_tests)}] {test_case.category:15s} - {test_case.description[:60]:60s}")
        
        self.print_summary()
    
    def run_test(self, test_case: TestCase) -> TestResult:
        """Run a single test case."""
        try:
            # Get prediction
            result = self.predictor.predict(test_case.text, use_rules=True)
            
            # Get rule patterns
            rule_result = self.rule_detector.detect(test_case.text)
            patterns_found = len(rule_result.detected_patterns)
            
            predicted_label = result["label"]
            confidence = result["confidence"]
            
            # Check if test passed
            label_correct = predicted_label == test_case.expected_label
            confidence_ok = confidence >= test_case.min_confidence or not label_correct
            passed = label_correct and confidence_ok
            
            test_result = TestResult(
                test_case=test_case,
                predicted_label=predicted_label,
                confidence=confidence,
                rule_patterns_found=patterns_found,
                passed=passed,
            )
        except Exception as e:
            test_result = TestResult(
                test_case=test_case,
                predicted_label="ERROR",
                confidence=0.0,
                rule_patterns_found=0,
                passed=False,
                error=str(e),
            )
        
        self.results.append(test_result)
        return test_result
    
    def print_summary(self) -> None:
        """Print summary of all results."""
        print("\n" + "=" * 100)
        print("TEST RESULTS SUMMARY".center(100))
        print("=" * 100)
        
        # Group by category
        by_category: dict[str, list[TestResult]] = {}
        for result in self.results:
            category = result.test_case.category
            if category not in by_category:
                by_category[category] = []
            by_category[category].append(result)
        
        # Print results by category
        total_passed = 0
        total_tests = 0
        
        for category in ["obvious_fake", "subtle_fake", "real_news", "edge_case"]:
            if category not in by_category:
                continue
            
            results_in_cat = by_category[category]
            passed = sum(1 for r in results_in_cat if r.passed)
            total = len(results_in_cat)
            
            total_passed += passed
            total_tests += total
            
            status_emoji = "✅" if passed == total else "⚠️" if passed > 0 else "❌"
            print(f"\n{status_emoji} {category.upper():20s}: {passed:2d}/{total:2d} passed ({passed/total*100:5.1f}%)")
            
            # Show failures
            failures = [r for r in results_in_cat if not r.passed]
            for result in failures:
                print(f"  ❌ {result.test_case.description}")
                print(f"     Expected: {result.test_case.expected_label}, Got: {result.predicted_label} ({result.confidence:.2%})")
                if result.error:
                    print(f"     Error: {result.error}")
        
        # Overall summary
        print("\n" + "=" * 100)
        print(f"OVERALL: {total_passed}/{total_tests} tests passed ({total_passed/total_tests*100:.1f}%)")
        print("=" * 100)
    
    def print_detailed_report(self) -> None:
        """Print detailed report for all tests."""
        print("\n" + "=" * 100)
        print("DETAILED TEST REPORT".center(100))
        print("=" * 100)
        
        for idx, result in enumerate(self.results, 1):
            test = result.test_case
            status = "✅ PASS" if result.passed else "❌ FAIL"
            
            print(f"\n[{idx:2d}] {status} | {test.category}")
            print(f"Description: {test.description}")
            print(f"Text: \"{test.text[:80]}{'...' if len(test.text) > 80 else ''}\"")
            print(f"Expected: {test.expected_label} | Got: {result.predicted_label}")
            print(f"Confidence: {result.confidence:.4f} (min: {test.min_confidence:.2f})")
            print(f"Rule patterns found: {result.rule_patterns_found}")
            
            if result.error:
                print(f"Error: {result.error}")
    
    def generate_qa_report(self) -> dict:
        """Generate structured QA report."""
        by_category: dict[str, list[TestResult]] = {}
        for result in self.results:
            category = result.test_case.category
            if category not in by_category:
                by_category[category] = []
            by_category[category].append(result)
        
        report = {
            "title": "Fake News Detection System - QA Report",
            "total_tests": len(self.results),
            "total_passed": sum(1 for r in self.results if r.passed),
            "pass_rate": sum(1 for r in self.results if r.passed) / len(self.results) * 100,
            "by_category": {},
            "failure_analysis": [],
            "recommendations": [],
        }
        
        for category, results in by_category.items():
            passed = sum(1 for r in results if r.passed)
            report["by_category"][category] = {
                "total": len(results),
                "passed": passed,
                "pass_rate": passed / len(results) * 100,
            }
        
        # Analyze failures
        for result in self.results:
            if not result.passed:
                report["failure_analysis"].append({
                    "category": result.test_case.category,
                    "description": result.test_case.description,
                    "expected": result.test_case.expected_label,
                    "got": result.predicted_label,
                    "confidence": float(result.confidence),
                    "error": result.error,
                })
        
        # Add recommendations
        report["recommendations"] = self._generate_recommendations(report)
        
        return report
    
    def _generate_recommendations(self, report: dict) -> list[str]:
        """Generate recommendations based on test results."""
        recommendations = []
        
        # Check by category performance
        by_cat = report["by_category"]
        
        if by_cat.get("obvious_fake", {}).get("pass_rate", 0) < 80:
            recommendations.append(
                "Obvious fake news detection needs improvement. "
                "Consider increasing rule_weight or retraining model focus on extreme patterns."
            )
        
        if by_cat.get("subtle_fake", {}).get("pass_rate", 0) < 60:
            recommendations.append(
                "Subtle fake news detection is weak. "
                "Add more training data with subtle patterns and increase model ensemble weight for transformer."
            )
        
        if by_cat.get("real_news", {}).get("pass_rate", 0) < 90:
            recommendations.append(
                "Real news is being incorrectly flagged. "
                "Reduce rule_weight or improve rule precision to avoid false positives."
            )
        
        if report["pass_rate"] < 80:
            recommendations.append(
                "Overall accuracy needs improvement. "
                "Consider: 1) Fine-tune transformer on domain data, "
                "2) Adjust rule weights, 3) Get more training data."
            )
        else:
            recommendations.append(
                "System is performing well. Continue monitoring with production data."
            )
        
        return recommendations


def main():
    """Run QA test suite."""
    suite = QATestSuite()
    suite.run_all_tests()
    suite.print_detailed_report()
    
    # Generate JSON report
    report = suite.generate_qa_report()
    
    print("\n" + "=" * 100)
    print("QA REPORT (JSON)".center(100))
    print("=" * 100)
    print(json.dumps(report, indent=2))
    
    # Save report
    report_path = Path(__file__).parent / "qa_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✅ Report saved to: {report_path}")


if __name__ == "__main__":
    main()
