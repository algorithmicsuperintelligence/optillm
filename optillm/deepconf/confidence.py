"""
Confidence calculation utilities for DeepConf.

Implements various confidence metrics based on token-level probabilities:
- Token Entropy: H = -∑P(j) log P(j)
- Token Confidence: C = -(1/k) ∑log P(j) for top-k tokens
- Group Confidence: Sliding window averages
"""

import heapq
import math
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ConfidenceCalculator:
    """
    Calculates various confidence metrics for token-level assessment.
    """

    def __init__(self, window_size: int = 2048, top_k: int = 5):
        """
        Initialize the confidence calculator.

        Args:
            window_size: Size of sliding window for group confidence
            top_k: Number of top tokens for token confidence calculation
        """
        self.window_size = window_size
        self.top_k = top_k
        self.token_confidences = []
        self.group_confidences = []
        self._window_sum = 0.0
        self._window_tracked_len = 0
        self._trace_sum = 0.0
        self._trace_tracked_len = 0

    def reset(self):
        """Reset internal state for new trace."""
        self.token_confidences = []
        self.group_confidences = []
        self._window_sum = 0.0
        self._window_tracked_len = 0
        self._trace_sum = 0.0
        self._trace_tracked_len = 0

    def calculate_token_entropy(self, logits: torch.Tensor) -> float:
        """
        Calculate token entropy: H = -∑P(j) log P(j)

        Args:
            logits: Raw logits tensor for current token position

        Returns:
            Token entropy value
        """
        # Single log_softmax pass instead of separate softmax + log_softmax.
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        if not (torch.is_grad_enabled() and logits.requires_grad):
            log_probs.mul_(probs)
            return float(-log_probs.sum().item())
        entropy = -(probs * log_probs).sum().item()
        return float(entropy)

    def calculate_token_confidence(self, logits: torch.Tensor, k: Optional[int] = None) -> float:
        """
        Calculate token confidence: C = -(1/k) ∑log P(j) for top-k tokens

        Uses the exact identity -(1/k) ∑(z_i - logsumexp(z)) = logsumexp(z) - (1/k) ∑z_i
        to avoid materializing a full-vocabulary log_softmax tensor.

        Args:
            logits: Raw logits tensor for current token position
            k: Number of top tokens to consider (default: self.top_k)

        Returns:
            Token confidence value
        """
        if k is None:
            k = self.top_k

        vocab_size = logits.shape[-1]
        if k <= 0 or vocab_size == 0:
            return 0.0
        k_eff = min(k, vocab_size)

        # On CPU for contiguous 1-D float32/float64 tensors without autograd,
        # O(V) Introselect via np.partition avoids O(V log k) torch.topk overhead
        # and full-vocabulary log_softmax allocation while remaining exact.
        if (
            logits.device.type == "cpu"
            and logits.ndim == 1
            and logits.is_contiguous()
            and logits.dtype in (torch.float32, torch.float64)
            and not (torch.is_grad_enabled() and logits.requires_grad)
        ):
            arr = logits.numpy()
            top_mean = float(np.partition(arr, vocab_size - k_eff)[vocab_size - k_eff:].mean())
            return float(torch.logsumexp(logits, dim=-1).item()) - top_mean

        top_vals, _ = torch.topk(logits, k=k_eff, dim=-1)
        lse = torch.logsumexp(logits, dim=-1)
        if logits.ndim == 1:
            confidence = lse - top_vals.mean()
        else:
            confidence = (lse - top_vals.mean(dim=-1)).mean()
        return float(confidence.item())

    def add_token_confidence(self, logits: torch.Tensor) -> float:
        """
        Add a new token's confidence and update group statistics.

        Args:
            logits: Raw logits tensor for current token position

        Returns:
            Token confidence value
        """
        confidence = self.calculate_token_confidence(logits)
        self.token_confidences.append(confidence)
        n = len(self.token_confidences)

        # Maintain O(1) running trace and sliding-window sums.
        if self._trace_tracked_len == n - 1:
            self._trace_sum += confidence
        else:
            self._trace_sum = math.fsum(self.token_confidences)
        self._trace_tracked_len = n

        # Update group confidence in O(1) once the sliding window is full.
        if n >= self.window_size:
            self._update_group_confidence()

        return confidence

    def _update_group_confidence(self):
        """Update group confidence based on current sliding window in O(1)."""
        n = len(self.token_confidences)
        if n < self.window_size:
            return

        if self._window_tracked_len == n - 1 and n > self.window_size:
            self._window_sum += self.token_confidences[-1] - self.token_confidences[n - 1 - self.window_size]
        else:
            self._window_sum = math.fsum(self.token_confidences[n - self.window_size:])
        self._window_tracked_len = n

        self.group_confidences.append(float(self._window_sum / self.window_size))

    def get_current_group_confidence(self) -> Optional[float]:
        """
        Get the most recent group confidence.

        Returns:
            Most recent group confidence or None if not available
        """
        if not self.group_confidences:
            return None
        return self.group_confidences[-1]

    def get_average_trace_confidence(self) -> float:
        """
        Calculate average confidence across all tokens in the trace.

        Returns:
            Average confidence value
        """
        n = len(self.token_confidences)
        if n == 0:
            return 0.0
        if self._trace_tracked_len == n:
            return float(self._trace_sum / n)
        return float(math.fsum(self.token_confidences) / n)

    def _trace_group_confidences(self) -> List[float]:
        """
        Group confidences of the whole trace. A trace shorter than the window
        forms a single group of all its tokens, as in the DeepConf reference
        implementation, rather than having no groups at all.

        Returns:
            List of group confidences (empty only for an empty trace)
        """
        if self.group_confidences:
            return self.group_confidences
        if self.token_confidences:
            return [self.get_average_trace_confidence()]
        return []

    def get_bottom_10_percent_confidence(self) -> float:
        """
        Calculate average confidence of bottom 10% groups.

        Returns:
            Bottom 10% group confidence
        """
        group_confidences = self._trace_group_confidences()
        if not group_confidences:
            return 0.0

        num_bottom = max(1, len(group_confidences) // 10)
        bottom_confidences = heapq.nsmallest(num_bottom, group_confidences)
        return float(math.fsum(bottom_confidences) / num_bottom)
    
    def get_lowest_group_confidence(self) -> float:
        """
        Get the minimum confidence across all groups.
        
        Returns:
            Lowest group confidence
        """
        group_confidences = self._trace_group_confidences()
        if not group_confidences:
            return 0.0
        return min(group_confidences)
    
    def get_trace_statistics(self) -> Dict[str, float]:
        """
        Get comprehensive confidence statistics for the current trace.
        
        Returns:
            Dictionary with various confidence metrics
        """
        return {
            "average_confidence": self.get_average_trace_confidence(),
            "bottom_10_percent": self.get_bottom_10_percent_confidence(),
            "lowest_group": self.get_lowest_group_confidence(),
            "current_group": self.get_current_group_confidence() or 0.0,
            "num_tokens": len(self.token_confidences),
            "num_groups": len(self.group_confidences)
        }

class ConfidenceThresholdCalibrator:
    """
    Calibrates confidence thresholds based on warmup traces.
    """
    
    def __init__(self, variant: str = "low"):
        """
        Initialize the threshold calibrator.
        
        Args:
            variant: "low" (aggressive, top 10%) or "high" (conservative, top 90%)
        """
        self.variant = variant
        self.warmup_confidences = []
    
    def add_warmup_trace(self, confidence_stats: Dict[str, float]):
        """
        Add confidence statistics from a warmup trace.
        
        Args:
            confidence_stats: Dictionary with confidence metrics
        """
        self.warmup_confidences.append(confidence_stats)
    
    def calculate_threshold(self, metric: str = "average_confidence") -> float:
        """
        Calculate the confidence threshold based on warmup traces.
        
        Args:
            metric: Which confidence metric to use for threshold calculation
            
        Returns:
            Calculated threshold value
        """
        if not self.warmup_confidences:
            logger.warning("No warmup traces available for threshold calculation")
            return 0.0
        
        confidences = [stats[metric] for stats in self.warmup_confidences]
        
        if self.variant == "low":
            # DeepConf-low: 90th percentile (keeps top 10%)
            threshold = np.percentile(confidences, 90)
        else:
            # DeepConf-high: 10th percentile (keeps top 90%) 
            threshold = np.percentile(confidences, 10)
        
        logger.info(f"Calculated {self.variant} threshold: {threshold:.4f} for metric: {metric}")
        return threshold
    
    def should_terminate_trace(self, current_confidence: float, threshold: float) -> bool:
        """
        Determine if current trace should be terminated based on confidence.
        
        Args:
            current_confidence: Current confidence value
            threshold: Threshold for termination
            
        Returns:
            True if trace should be terminated
        """
        return current_confidence < threshold