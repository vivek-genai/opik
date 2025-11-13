from opik.evaluation.metrics import base_metric, score_result
from typing import Optional
import re


class ResearchQualityMetric(base_metric.BaseMetric):
    """
    Evaluates overall research quality based on:
    - Presence of specific facts/statistics
    - Professional language
    - Proper structure
    """

    def __init__(self):
        super().__init__(name="research_quality")

    def score(
            self, 
            output: str,
            input: Optional[str] = None,
            **kwargs
    ) -> score_result.ScoreResult:
        """
        Score research quality on a scale of 0.0 to 1.0
        
        Args:
            output: The agent's output text
            input: The original input/topic (optional)

        Returns:
            ScoreResult with value and reasoning
        """
        score = 0.0
        reasons = []

        # Check 1: Length is adequate (not too short or verbose)
        word_count = len(output.split())
        if 50 <= word_count <= 200:
            score += 0.3
            reasons.append(f"✓ Good length ({word_count} words)")
        elif word_count < 50:
            reasons.append(f"x Too brief ({word_count} words)")
        else:
            reasons.append(f"x Too verbose ({word_count} words)")

        # Check 2: Contains specific facts (numbers, percentages, dates)
        has_numbers = bool(re.search(r'\d+', output))
        has_percentage = bool(re.search(r'\d+%', output))
        has_year = bool(re.search(r'20(2[0-9]|1[0-9])', output))

        fact_count = sum([has_numbers, has_percentage, has_year])
        if fact_count >= 2:
            score += 0.3
            reasons.append(f"✓ Contains specific facts ({fact_count} indicators)")
        else:
            reasons.append(f"x Lacks specific facts ({fact_count} indicators)")

        # Check 3: Professional structure (proper sentences, paragraphs)
        sentence_count = len(re.split(r'[.!?]+', output.strip()))
        if sentence_count >= 3:
            score += 0.2
            reasons.append(f"✓ Well-structured ({sentence_count} sentences)")
        else:
            reasons.append(f"x Poorly structured ({sentence_count} sentences)")
        
        # Check 4: No obvious errors or placeholders
        error_indicators =  ['TODO', 'placeholder', 'xxx', '[insert', 'N/A']
        has_errors = any(indicator.lower() in output.lower() for indicator in error_indicators)
        if not has_errors:
            score += 0.2
            reasons.append("✓ No obvious errors or placeholders")
        else:
            reasons.append("x Contains error indicators")

        reason_text = " | ".join(reasons)

        return score_result.ScoreResult(
            name=self.name,
            value=score,
            reason=reason_text
        )
    
class CompletionMetric(base_metric.BaseMetric):
    """
    Evaluates if the output addresses all required aspects:
    - Answers the topic/question
    - Includes practical applications
    - Mentions recent developments
    """
    
    def __init__(self):
        super().__init__(name="completion")
    
    def score(
        self,
        output: str,
        input: Optional[str] = None,
        **kwargs
    ) -> score_result.ScoreResult:
        """
        Score completeness on a scale of 0.0 to 1.0
        
        Args:
            output: The agent's output text
            input: The original input/topic
        
        Returns:
            ScoreResult with value and reasoning
        """
        score = 0.0
        reasons = []
        
        # Check 1: Output is not empty or trivial
        if len(output.strip()) > 50:
            score += 0.3
            reasons.append("✓ Substantial output provided")
        else:
            reasons.append("✗ Output is too brief")
        
        # Check 2: Mentions practical applications or implications
        practical_keywords = [
            'application', 'use case', 'implementation', 'practice',
            'benefit', 'advantage', 'help', 'enable', 'improve'
        ]
        has_practical = any(kw in output.lower() for kw in practical_keywords)
        if has_practical:
            score += 0.3
            reasons.append("✓ Includes practical applications")
        else:
            reasons.append("✗ Missing practical applications")
        
        # Check 3: Mentions recent developments (years 2020+)
        recent_years = ['2020', '2021', '2022', '2023', '2024', '2025']
        mentions_recent = any(year in output for year in recent_years)
        if mentions_recent:
            score += 0.2
            reasons.append("✓ References recent developments")
        else:
            reasons.append("✗ No recent timeframe mentioned")
        
        # Check 4: Topic relevance (if input provided)
        if input:
            # Extract key terms from input (simple word matching)
            input_words = set(input.lower().split())
            output_words = set(output.lower().split())
            overlap = len(input_words & output_words) / max(len(input_words), 1)
            
            if overlap > 0.3:
                score += 0.2
                reasons.append(f"✓ Topic-relevant ({overlap:.0%} keyword overlap)")
            else:
                reasons.append(f"✗ May not address topic ({overlap:.0%} overlap)")
        
        reason_text = " | ".join(reasons)
        
        return score_result.ScoreResult(
            name=self.name,
            value=score,
            reason=reason_text
        )


class RelevanceMetric(base_metric.BaseMetric):
    """
    Evaluates if the output stays on-topic and avoids:
    - Off-topic content
    - Generic/vague statements
    - Irrelevant information
    """
    
    def __init__(self):
        super().__init__(name="relevance")
    
    def score(
        self,
        output: str,
        input: Optional[str] = None,
        **kwargs
    ) -> score_result.ScoreResult:
        """
        Score relevance on a scale of 0.0 to 1.0
        
        Args:
            output: The agent's output text
            input: The original input/topic
        
        Returns:
            ScoreResult with value and reasoning
        """
        score = 0.0
        reasons = []
        
        # Check 1: Not overly generic
        generic_phrases = [
            'it is important to note',
            'in conclusion',
            'in summary',
            'it depends',
            'there are many'
        ]
        generic_count = sum(1 for phrase in generic_phrases if phrase in output.lower())
        
        if generic_count <= 1:
            score += 0.3
            reasons.append("✓ Avoids generic language")
        else:
            reasons.append(f"✗ Too generic ({generic_count} generic phrases)")
        
        # Check 2: Specific terminology (indicates domain knowledge)
        # Count technical/specific terms (capitalized words, hyphenated terms)
        technical_terms = len(re.findall(r'\b[A-Z][a-z]+(?:-[A-Z][a-z]+)*\b', output))
        
        if technical_terms >= 3:
            score += 0.3
            reasons.append(f"✓ Uses specific terminology ({technical_terms} terms)")
        else:
            reasons.append(f"✗ Lacks specific terminology ({technical_terms} terms)")
        
        # Check 3: Focused content (not rambling)
        sentences = re.split(r'[.!?]+', output.strip())
        avg_sentence_length = sum(len(s.split()) for s in sentences if s) / max(len(sentences), 1)
        
        if 10 <= avg_sentence_length <= 25:
            score += 0.2
            reasons.append(f"✓ Focused sentences (avg {avg_sentence_length:.0f} words)")
        else:
            reasons.append(f"✗ Sentence length issues (avg {avg_sentence_length:.0f} words)")
        
        # Check 4: Topic keywords present (if input provided)
        if input:
            # Extract main keywords from input
            input_keywords = [w for w in input.lower().split() if len(w) > 4]
            output_lower = output.lower()
            keyword_matches = sum(1 for kw in input_keywords if kw in output_lower)
            
            if keyword_matches >= len(input_keywords) * 0.5:
                score += 0.2
                reasons.append(f"✓ Addresses topic keywords ({keyword_matches}/{len(input_keywords)})")
            else:
                reasons.append(f"✗ Missing key terms ({keyword_matches}/{len(input_keywords)})")
        
        reason_text = " | ".join(reasons)
        
        return score_result.ScoreResult(
            name=self.name,
            value=score,
            reason=reason_text
        )

