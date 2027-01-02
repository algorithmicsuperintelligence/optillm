"""
Steering vector manager for AutoThink.

This module provides functionality to load and apply steering vectors
from Hugging Face datasets during inference.
"""

import torch
import logging
import random
import json
import datasets
from typing import Dict, List, Any, Tuple, Optional, Union
from collections import defaultdict

logger = logging.getLogger(__name__)

class SteeringVectorManager:
    """
    Manager for loading and applying steering vectors from a dataset.
    """
    
    def __init__(
        self, 
        dataset_name: str,
        target_layer: int = 19,
        cache_dir: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the steering vector manager.
        
        Args:
            dataset_name: Name of the HuggingFace dataset containing steering vectors
            target_layer: Target layer for applying steering vectors
            cache_dir: Directory for caching the dataset
            device: Device to use for tensors
        """
        self.dataset_name = dataset_name
        self.target_layer = target_layer
        self.cache_dir = cache_dir
        self.device = device or (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )
        
        # Storage for steering vectors
        self.steering_vectors = []
        self.pattern_to_vectors = {}
        self.tokenized_contexts = {}
        self._context_key_index: Dict[str, Dict[str, Any]] = {}
        self._context_index_len: int = 0
        
        # Default steering strengths
        self.default_strength = 2.0
        self.pattern_strengths = {
            "depth_and_thoroughness": 2.5,
            "numerical_accuracy": 2.0, 
            "self_correction": 3.0,
            "exploration": 2.0,
            "organization": 1.5,
            "unknown": 1.0
        }
        
        # If dataset is provided, load it
        if dataset_name:
            self.load_dataset()
        
    def load_dataset(self):
        """Load steering vectors from the HuggingFace dataset."""
        try:
            logger.info(f"Loading steering vectors from dataset: {self.dataset_name}")
            
            # Load the dataset
            dataset = datasets.load_dataset(self.dataset_name, cache_dir=self.cache_dir)
            
            # Get the main split (usually 'train')
            main_split = list(dataset.keys())[0]
            vector_data = dataset[main_split]
            
            # Load each item as a steering vector
            self._context_key_index = {}
            for item in vector_data:
                # Convert dataset item to proper format
                vector = self._process_dataset_item(item)
                if vector:
                    self.steering_vectors.append(vector)
                    vector_context = vector.get("pivot_context", "")
                    vector_key = vector_context[-100:] if len(vector_context) >= 100 else vector_context
                    self._context_key_index.setdefault(vector_key, vector)

                    # Group by reasoning pattern
                    pattern = vector.get("reasoning_pattern", "unknown")
                    if pattern not in self.pattern_to_vectors:
                        self.pattern_to_vectors[pattern] = []
                    self.pattern_to_vectors[pattern].append(vector)

            self._context_index_len = len(self.steering_vectors)

            logger.info(f"Loaded {len(self.steering_vectors)} steering vectors")
            logger.info(f"Found {len(self.pattern_to_vectors)} reasoning patterns: {list(self.pattern_to_vectors.keys())}")

            # Log the first vector for debugging
            if self.steering_vectors:
                first_vector = self.steering_vectors[0]
                logger.info(f"First vector sample - pattern: {first_vector.get('reasoning_pattern', 'missing')}")
                if 'pivot_context' in first_vector:
                    context_len = len(first_vector['pivot_context'])
                    logger.info(f"First vector pivot_context length: {context_len}")

        except Exception as e:
            logger.error(f"Error loading steering vectors: {e}")
            self.steering_vectors = []
            self.pattern_to_vectors = {}
            self._context_key_index = {}
            self._context_index_len = 0
    
    def _process_dataset_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a dataset item into a steering vector.
        
        Args:
            item: Dataset item
            
        Returns:
            Processed steering vector or None if invalid
        """
        try:
            # Check if item has the required fields
            required_fields = ["pivot_context", "steering_vector", "reasoning_pattern"]
            if not all(field in item for field in required_fields):
                return None
            
            # Convert steering_vector to a proper format if it's a string or list
            steering_vector = item["steering_vector"]
            if isinstance(steering_vector, str):
                # Try to parse JSON string
                try:
                    steering_vector = json.loads(steering_vector)
                except json.JSONDecodeError:
                    # Try comma-separated format
                    steering_vector = [float(x) for x in steering_vector.strip("[]").split(",")]
            
            # Ensure we have a proper list
            if not isinstance(steering_vector, list):
                logger.warning(f"Invalid steering vector format: {type(steering_vector)}")
                return None
            
            # Create the steering vector dictionary
            vector = {
                "pivot_context": item["pivot_context"],
                "pivot_token": item.get("pivot_token", ""),
                "pivot_token_id": item.get("pivot_token_id", -1),
                "prob_before": item.get("prob_before", 0.0),
                "prob_after": item.get("prob_after", 0.0),
                "prob_delta": item.get("prob_delta", 0.0),
                "model_id": item.get("model_id", ""),
                "task_type": item.get("task_type", "unknown"),
                "steering_vector": steering_vector,
                "cluster_id": item.get("cluster_id", -1),
                "reasoning_pattern": item.get("reasoning_pattern", "unknown"),
                "cluster_vector": item.get("cluster_vector", steering_vector),
                "steering_layer": item.get("steering_layer", self.target_layer),
            }
            
            return vector
        
        except Exception as e:
            logger.error(f"Error processing dataset item: {e}")
            return None
    
    def create_tokenized_contexts(self, tokenizer):
        """
        Pre-tokenize context patterns for efficient matching during generation.
        Similar to how guided mode does token-based matching.
        
        Args:
            tokenizer: Tokenizer for encoding contexts
        """
        # Get configurations - use similar defaults as ThinkDeeperProcessor
        max_pts_tokens = 256  # Maximum tokens to store for matching
        
        count = 0
        for vector in self.steering_vectors:
            # Get the context
            context = vector.get("pivot_context", "")
            if not context:
                continue
                
            # Pre-tokenize the context for faster matching during generation
            tokenized_context = tokenizer.encode(context, add_special_tokens=False)
            
            # Keep only up to max_pts_tokens - no point storing more than our history capacity
            if len(tokenized_context) > max_pts_tokens:
                # Get only the last max_pts_tokens (most important for matching)
                tokenized_context = tokenized_context[-max_pts_tokens:]
            
            # Store the tokenized context with its corresponding vector
            tuple_key = tuple(tokenized_context)
            self.tokenized_contexts[tuple_key] = vector
            
            # Store additional shorter versions for partial matching during early generation
            # Create shorter suffixes for early matching when context is still building up
            for suffix_len in [4, 8, 12]:
                if len(tokenized_context) > suffix_len:
                    suffix = tokenized_context[-suffix_len:]
                    suffix_tuple = tuple(suffix)
                    # Only store if not already present (avoid overwriting longer matches)
                    if suffix_tuple not in self.tokenized_contexts:
                        self.tokenized_contexts[suffix_tuple] = vector
            
            count += 1
            
        # Log statistics about the tokenized contexts
        logger.info(f"STEERING: Pre-tokenized {count} contexts into {len(self.tokenized_contexts)} token patterns")
        
        # Count patterns by length for debugging
        length_counts = {}
        for key in self.tokenized_contexts.keys():
            length = len(key)
            if length not in length_counts:
                length_counts[length] = 0
            length_counts[length] += 1
        
        logger.info(f"STEERING: Token pattern length distribution: {sorted(length_counts.items())}")
    
    def get_steering_strength(self, pattern: str) -> float:
        """
        Get the steering strength for a specific pattern.
        
        Args:
            pattern: The reasoning pattern
            
        Returns:
            The steering strength
        """
        return self.pattern_strengths.get(pattern, self.default_strength)
    
    def set_steering_strength(self, pattern: str, strength: float):
        """
        Set the steering strength for a specific pattern.
        
        Args:
            pattern: The reasoning pattern
            strength: The steering strength
        """
        self.pattern_strengths[pattern] = strength
        logger.info(f"STEERING: Set strength for {pattern} to {strength}")
    
    def get_pattern_vectors(self, pattern: str) -> List[Dict[str, Any]]:
        """
        Get all steering vectors for a specific reasoning pattern.
        
        Args:
            pattern: The reasoning pattern
            
        Returns:
            List of steering vectors
        """
        return self.pattern_to_vectors.get(pattern, [])
        
    def _ensure_context_index(self) -> Dict[str, Dict[str, Any]]:
        """Ensure O(1) context-key lookup table stays synchronized with steering_vectors."""
        current_len = len(self.steering_vectors)
        if current_len != self._context_index_len:
            index: Dict[str, Dict[str, Any]] = {}
            for vector in self.steering_vectors:
                vector_context = vector.get("pivot_context", "")
                vector_key = vector_context[-100:] if len(vector_context) >= 100 else vector_context
                # Preserve original first-match semantics.
                index.setdefault(vector_key, vector)
            self._context_key_index = index
            self._context_index_len = current_len
        return self._context_key_index

    def get_steering_vector(self, context: str, match_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get the most appropriate steering vector for a context.

        Args:
            context: The current generation context.
            match_key: Optional key for matching.

        Returns:
            Dictionary with steering data or None if no match.
        """
        if match_key is None:
            return None

        index = self._ensure_context_index()
        vector = index.get(match_key)
        if vector is not None:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"STEERING: Context match found for '{vector.get('pivot_token', '')}' "
                    f"with pattern {vector.get('reasoning_pattern', 'unknown')}"
                )
            return vector

        if logger.isEnabledFor(logging.DEBUG) and random.random() < 0.001:
            logger.debug(f"STEERING: Match failed - key length: {len(match_key)}")
            logger.debug(f"STEERING: Match key sample: '{match_key[:20]}...'")

        return None

class SteeringHook:
    """Hook for applying steering vectors during generation."""
    
    def __init__(self, manager: SteeringVectorManager, layer_num: int, tokenizer=None):
        """
        Initialize the steering hook.
        
        Args:
            manager: The steering vector manager
            layer_num: The layer number to apply steering to
            tokenizer: Tokenizer for token-based matching
        """
        self.manager = manager
        self.layer_num = layer_num
        self.tokenizer = tokenizer
        
        # For text-based matching (original approach)
        self.context_buffer = ""
        
        # For token-based matching (guided-style approach)
        self.token_history = []  # Store token IDs for matching
        self.max_history = 256   # Maximum tokens to keep in history
        
        # State tracking
        self.match_found = False
        self.current_vector = None
        self.last_pattern = None
        
        # Single pattern for entire request
        self.active_pattern = None  # Currently active pattern
        self.generation_started = False

        # Single-entry prepared tensor for the currently active steering vector
        # (cleared on reset() so no cross-request state is retained)
        self._prepared_raw = None
        self._prepared_dtype = None
        self._prepared_device = None
        self._prepared_norm = None

        # Lazy suffix index over manager.tokenized_contexts for O(distinct lengths) lookup
        self._token_index_dict_id = None
        self._token_index_len = -1
        self._full_by_len: Dict[int, Dict[Tuple[int, ...], Tuple[Dict[str, Any], int]]] = {}
        self._partial_by_len: Dict[int, Dict[Tuple[int, ...], Tuple[Dict[str, Any], int]]] = {}
        self._fuzzy_contexts: List[Tuple[Tuple[int, ...], Dict[str, Any]]] = []

        logger.info(f"STEERING: Initialized hook for layer {layer_num}")

    def __call__(self, module, input_tensors, output):
        """
        Apply steering to the output of a layer.

        Args:
            module: The module being hooked
            input_tensors: The input tensors
            output: The output tensor

        Returns:
            Modified output tensor
        """
        # Use a try-except block around the entire function to prevent crashing
        try:
            # Skip if no active pattern is set
            if not self.active_pattern:
                return output

            # Apply steering vector (only if we have an active pattern)
            if self.current_vector is not None:
                # Get the appropriate steering strength
                pattern = self.current_vector.get("reasoning_pattern", "unknown")
                strength = self.manager.get_steering_strength(pattern)

                # Keep strength within safe bounds - use lower values for better stability
                safe_strength = min(max(strength, 0.1), 2.0)  # Limit between 0.1 and 2.0

                # Log when pattern changes
                if pattern != self.last_pattern:
                    logger.info(f"STEERING: Switching to {pattern} reasoning pattern with strength {safe_strength}")
                    self.last_pattern = pattern
                elif logger.isEnabledFor(logging.INFO) and random.random() < 0.05:
                    # Log periodically that steering is still active
                    logger.info(f"STEERING: Still applying {pattern} pattern with strength {safe_strength}")

                # Apply the steering vector using our safer function
                try:
                    if isinstance(output, tuple):
                        # Some models return a tuple where the first element is the hidden states
                        hidden_states = output[0]

                        # Apply steering - if it fails, return original
                        try:
                            # Create a new reference for the modified hidden states
                            modified_hidden_states = self._apply_steering_vector(hidden_states, self.current_vector, safe_strength)
                            # Validate the result has the right shape
                            if modified_hidden_states.shape == hidden_states.shape:
                                # Create a new tuple with the modified hidden states
                                return (modified_hidden_states,) + output[1:]
                            else:
                                logger.error(f"STEERING: Modified hidden states have wrong shape. Expected {hidden_states.shape}, got {modified_hidden_states.shape}")
                                return output
                        except Exception as e:
                            logger.error(f"STEERING: Error applying steering to tuple output: {e}")
                            return output
                    else:
                        # Direct tensor output
                        try:
                            # Apply steering directly
                            return self._apply_steering_vector(output, self.current_vector, safe_strength)
                        except Exception as e:
                            logger.error(f"STEERING: Error applying steering to direct output: {e}")
                            return output

                except Exception as e:
                    logger.error(f"STEERING: Unexpected error in steering application: {e}")
                    return output

            return output
        except Exception as e:
            logger.error(f"STEERING: Critical error in hook: {e}")
            return output

    def _get_normalized_vector(
        self,
        steering_vector: Dict[str, Any],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Prepare and reuse the L2-normalized tensor for the active steering vector."""
        if "steering_vector" in steering_vector:
            vector_data = steering_vector["steering_vector"]
        elif "cluster_vector" in steering_vector:
            vector_data = steering_vector["cluster_vector"]
        else:
            logger.warning("STEERING: No valid vector found in steering data")
            return None

        if (
            self._prepared_norm is not None
            and self._prepared_raw is vector_data
            and self._prepared_dtype == dtype
            and self._prepared_device == device
        ):
            return self._prepared_norm

        try:
            vector = torch.tensor(vector_data, dtype=dtype, device=device)
        except Exception as e:
            logger.error(f"STEERING: Error converting vector to tensor: {e}")
            return None

        if vector.ndim != 1:
            logger.error(f"STEERING: Shape mismatch - expected 1-D vector, got {vector.shape}")
            return None

        vector_norm = torch.nn.functional.normalize(vector, dim=0)
        self._prepared_raw = vector_data
        self._prepared_dtype = dtype
        self._prepared_device = device
        self._prepared_norm = vector_norm
        return vector_norm

    def _apply_steering_vector(
        self,
        hidden_states: torch.Tensor,
        steering_vector: Dict[str, Any],
        scaling_factor: float = 2.0,
    ) -> torch.Tensor:
        """
        Apply a steering vector to hidden states without mutating the input or
        detaching autograd.

        Args:
            hidden_states: The hidden states tensor
            steering_vector: Dictionary with steering vector data
            scaling_factor: Factor to scale the steering vector by

        Returns:
            Modified hidden states tensor
        """
        try:
            hs_shape = hidden_states.shape
            if len(hs_shape) < 3 or hs_shape[0] <= 0 or hs_shape[1] <= 0:
                logger.error(f"STEERING: Hidden states shape not suitable for steering: {hs_shape}")
                return hidden_states

            vector_norm = self._get_normalized_vector(
                steering_vector, hidden_states.dtype, hidden_states.device
            )
            if vector_norm is None:
                return hidden_states

            if vector_norm.shape[0] != hs_shape[-1]:
                logger.error(f"STEERING: Shape mismatch - hidden_states: {hs_shape}, vector: {vector_norm.shape}")
                return hidden_states

            # Apply scaling based on prob_delta if available
            effective_scaling = scaling_factor
            if "prob_delta" in steering_vector:
                prob_delta = abs(steering_vector["prob_delta"])
                effective_scaling *= min(max(prob_delta, 0.1), 2.0)

            # Bound scaling factor for safety before applying sign
            safe_scaling = min(max(effective_scaling, 0.0), 3.0)
            if not steering_vector.get("is_positive", True):
                safe_scaling = -safe_scaling
            scaled_delta = vector_norm * safe_scaling

            # Compute only the single modified position and check finiteness on it
            # rather than scanning the entire [B, S, H] tensor with isnan/isinf.
            modified_pos = hidden_states[-1, -1, :] + scaled_delta
            if not torch.isfinite(modified_pos).all():
                logger.error("STEERING: NaN or inf values detected after applying vector, reverting to original")
                return hidden_states

            # Single-token decode (B=1, S=1): return zero-copy view of the modified position.
            if len(hs_shape) == 3 and hs_shape[0] == 1 and hs_shape[1] == 1:
                return modified_pos.view(1, 1, hs_shape[-1])

            # Non-mutating, autograd-safe single-copy update of [-1, -1, :].
            updated = hidden_states.clone()
            updated[-1, -1, :] = modified_pos
            return updated
        except Exception as e:
            logger.error(f"STEERING: Unexpected error applying steering vector: {e}")
            return hidden_states

    def update_token_history(self, new_tokens: List[int]):
        """
        Update the token history with new tokens.

        Args:
            new_tokens: New token IDs to add
        """
        # Add to token history
        self.token_history.extend(new_tokens)

        # Trim history if needed
        if len(self.token_history) > self.max_history:
            self.token_history = self.token_history[-self.max_history:]

        # Log token updates periodically
        if logger.isEnabledFor(logging.DEBUG) and random.random() < 0.01:
            logger.debug(f"STEERING: Token history updated, now has {len(self.token_history)} tokens")

    def update_context(self, new_tokens: str):
        """
        Update the context buffer with new tokens.

        Args:
            new_tokens: New tokens to add to the context.
        """
        # Both methods - text-based and token-based
        if self.tokenizer is not None:
            # Token-based approach (similar to guided mode)
            # Tokenize the new text
            token_ids = self.tokenizer.encode(new_tokens, add_special_tokens=False)

            if token_ids:  # Only proceed if we got tokens
                # Add to token history
                self.token_history.extend(token_ids)

                # Trim history if needed
                if len(self.token_history) > self.max_history:
                    self.token_history = self.token_history[-self.max_history:]

                # Log token updates periodically
                if logger.isEnabledFor(logging.DEBUG) and random.random() < 0.01:
                    logger.debug(f"STEERING: Token history updated, now has {len(self.token_history)} tokens")

        # Text-based approach (always update)
        # Update context buffer
        self.context_buffer += new_tokens

        # Keep only the last 500 characters
        if len(self.context_buffer) > 500:
            self.context_buffer = self.context_buffer[-500:]
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"STEERING: Context buffer trimmed to {len(self.context_buffer)} chars")

    def try_match(self):
        """
        Try to match the current context with a steering vector.
        Only allows one pattern to be selected for the entire generation.
        Tries both token-based and text-based matching approaches.
        """
        # If we already have an active pattern, don't try to match again
        if self.active_pattern:
            return False

        # Try both token-based and text-based matching
        match_result = False

        # First try token-based matching if available
        if self.tokenizer is not None and hasattr(self.manager, 'tokenized_contexts') and self.manager.tokenized_contexts:
            match_result = self._try_token_match()

        # If token matching fails, try text-based matching
        if not match_result:
            match_result = self._try_text_match()

        # Set generation started flag AFTER trying to match
        self.generation_started = True

        # If a match is found, set this as the permanent pattern for this generation
        if match_result and self.current_vector:
            new_pattern = self.current_vector.get("reasoning_pattern", "unknown")
            self.active_pattern = new_pattern
            logger.info(f"STEERING: Selected '{new_pattern}' pattern for this request")

        return match_result

    def _ensure_token_index(self) -> None:
        """Build suffix hash indices for O(distinct lengths) token matching."""
        ctx_dict = self.manager.tokenized_contexts
        if self._token_index_dict_id == id(ctx_dict) and self._token_index_len == len(ctx_dict):
            return

        full_by_len: Dict[int, Dict[Tuple[int, ...], Tuple[Dict[str, Any], int]]] = {}
        partial_by_len: Dict[int, Dict[Tuple[int, ...], Tuple[Dict[str, Any], int]]] = {}
        fuzzy_contexts: List[Tuple[Tuple[int, ...], Dict[str, Any]]] = []

        for tokenized_context, vector in ctx_dict.items():
            token_len = len(tokenized_context)
            # Full match prefers the latest entry at the same length (>= semantics).
            full_bucket = full_by_len.setdefault(token_len, {})
            full_bucket[tokenized_context] = (vector, token_len)

            # Partial match prefers the earliest entry at the same match_len (> semantics).
            partial_ml = max(4, token_len // 2)
            partial_bucket = partial_by_len.setdefault(partial_ml, {})
            partial_bucket.setdefault(tokenized_context[-partial_ml:], (vector, token_len))

            if token_len >= 8:
                fuzzy_contexts.append((tokenized_context, vector))

        self._full_by_len = full_by_len
        self._partial_by_len = partial_by_len
        self._fuzzy_contexts = fuzzy_contexts
        self._token_index_dict_id = id(ctx_dict)
        self._token_index_len = len(ctx_dict)

    def _try_token_match(self):
        """
        Try to match using token-based context (similar to guided mode).
        """
        history_len = len(self.token_history)
        if history_len < 4:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"STEERING: Not enough tokens to match ({history_len})")
            return False

        best_len = 0
        best_vector = None
        best_is_partial = True
        best_match_len = 0
        best_token_len = 0

        if logger.isEnabledFor(logging.DEBUG) and random.random() < 0.01:
            history_sample = self.token_history[-5:] if history_len >= 5 else self.token_history
            logger.debug(f"STEERING: Token matching with history (last {len(history_sample)} of {history_len} tokens): {history_sample}")

        self._ensure_token_index()

        # O(distinct lengths) exact full-match lookup
        for token_len, bucket in self._full_by_len.items():
            if history_len >= token_len:
                hit = bucket.get(tuple(self.token_history[-token_len:]))
                if hit is not None and token_len >= best_len:
                    best_len = token_len
                    best_vector, best_token_len = hit
                    best_is_partial = False
                    best_match_len = token_len

        # O(distinct partial lengths) exact partial-match lookup
        for match_len, bucket in self._partial_by_len.items():
            if 4 <= match_len <= history_len and match_len > best_len:
                hit = bucket.get(tuple(self.token_history[-match_len:]))
                if hit is not None:
                    vec, full_token_len = hit
                    if history_len < full_token_len:
                        best_len = match_len
                        best_vector = vec
                        best_is_partial = True
                        best_match_len = match_len
                        best_token_len = full_token_len

        # Apply best match if found
        if best_vector is not None:
            match_type = "PARTIAL" if best_is_partial else "FULL"
            self.match_found = True
            self.current_vector = best_vector
            pattern = best_vector.get("reasoning_pattern", "unknown")
            pivot_token = best_vector.get("pivot_token", "")

            logger.info(f"STEERING: Found {match_type} token match ({best_match_len}/{best_token_len} tokens) for {pattern} pattern")
            logger.info(f"STEERING: Pivot token: '{pivot_token}'")

            return True

        # If no match, try fuzzy matching with 70% similarity threshold
        if history_len >= 8 and not self.match_found:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("STEERING: No exact match found, trying fuzzy matching")
            best_similarity = 0.0
            token_history = self.token_history
            history_slices: Dict[int, List[int]] = {}
            for tokenized_context, vector in self._fuzzy_contexts:
                token_len = len(tokenized_context)
                match_len = history_len if history_len < token_len else token_len
                if match_len <= best_len:
                    continue

                last_tokens = history_slices.get(match_len)
                if last_tokens is None:
                    last_tokens = token_history[-match_len:]
                    history_slices[match_len] = last_tokens

                context_tokens = tokenized_context if match_len == token_len else tokenized_context[-match_len:]
                matches = sum(1 for a, b in zip(last_tokens, context_tokens) if a == b)
                similarity = matches / match_len

                if similarity >= 0.7:  # 70% similarity threshold
                    best_len = match_len
                    best_vector = vector
                    best_match_len = match_len
                    best_token_len = token_len
                    best_similarity = similarity

            # Apply fuzzy match if found
            if best_vector is not None:
                self.match_found = True
                self.current_vector = best_vector
                pattern = best_vector.get("reasoning_pattern", "unknown")
                pivot_token = best_vector.get("pivot_token", "")

                logger.info(f"STEERING: Found fuzzy match ({best_similarity:.2f} similarity) for {pattern} pattern")
                logger.info(f"STEERING: Pivot token: '{pivot_token}'")

                return True

        return False

    def _try_text_match(self):
        """Try to match using text-based context (original approach)."""
        # Skip if context buffer is too short
        if len(self.context_buffer) < 10:  # Require at least 10 chars for matching
            return False

        # Get the last 100 characters as the match key
        match_key = self.context_buffer[-100:] if len(self.context_buffer) >= 100 else self.context_buffer

        # Log context buffer periodically to debug
        if logger.isEnabledFor(logging.DEBUG) and random.random() < 0.01:
            logger.debug(f"STEERING: Current context buffer (last 50 chars): '{self.context_buffer[-50:]}'")
            logger.debug(f"STEERING: Matching with key (length {len(match_key)}): '{match_key[:20]}...'")

        # Try to find a matching steering vector using O(1) exact match
        vector = self.manager.get_steering_vector(self.context_buffer, match_key)

        if vector is not None:
            self.match_found = True
            self.current_vector = vector
            pattern = vector.get("reasoning_pattern", "unknown")
            pivot_token = vector.get("pivot_token", "")
            logger.info(f"STEERING: Found text match for {pattern} reasoning pattern")
            logger.info(f"STEERING: Pivot token: '{pivot_token}'")
            return True

        # Attempt fuzzy text matching as a fallback
        if len(match_key) >= 20:  # Only try for reasonably sized contexts
            best_match = None
            best_similarity = 0.0

            # Iterate pre-sliced keys from manager's O(1) index (first-match order preserved).
            for vector_key, vector in self.manager._ensure_context_index().items():
                if len(vector_key) < 20:
                    continue

                min_length = len(match_key) if len(match_key) < len(vector_key) else len(vector_key)
                matching_chars = sum(1 for a, b in zip(match_key, vector_key) if a == b)
                similarity = matching_chars / min_length if min_length > 0 else 0

                if similarity >= 0.7 and similarity > best_similarity:
                    best_similarity = similarity
                    best_match = vector

            if best_match is not None:
                self.match_found = True
                self.current_vector = best_match
                pattern = best_match.get("reasoning_pattern", "unknown")
                pivot_token = best_match.get("pivot_token", "")
                logger.info(f"STEERING: Found fuzzy text match ({best_similarity:.2f} similarity) for {pattern} pattern")
                logger.info(f"STEERING: Pivot token: '{pivot_token}'")
                return True

        return False

    def reset(self):
        """Reset the hook state for a new generation."""
        self.match_found = False
        self.current_vector = None

        # Clear both text and token histories
        self.context_buffer = ""
        self.token_history = []

        # Reset pattern and state tracking
        self.last_pattern = None
        self.active_pattern = None
        self.generation_started = False

        # Clear active-vector tensor preparation
        self._prepared_raw = None
        self._prepared_dtype = None
        self._prepared_device = None
        self._prepared_norm = None

        logger.info("STEERING: Hook state reset for new generation")

def install_steering_hooks(model, manager: SteeringVectorManager, tokenizer=None) -> List[Tuple]:
    """
    Install steering hooks on a model.
    
    Args:
        model: The model to install hooks on
        manager: The steering vector manager
        tokenizer: Tokenizer for token-based matching
        
    Returns:
        List of installed hooks
    """
    hooks = []
    
    # Target layer is specified in the manager
    layer_num = manager.target_layer
    logger.info(f"STEERING: Attempting to install hook on layer {layer_num}")
    
    # First, log model structure to help with debugging
    model_type = type(model).__name__
    logger.info(f"STEERING: Model type is {model_type}")
    if hasattr(model, 'config'):
        logger.info(f"STEERING: Model architecture is {model.config.architectures[0] if hasattr(model.config, 'architectures') else 'unknown'}")
    
    # Find the appropriate module - depends on model architecture
    module = None
    if hasattr(model, 'transformer'):
        logger.info("STEERING: Model has 'transformer' attribute")
        if hasattr(model.transformer, 'h') and layer_num < len(model.transformer.h):
            module = model.transformer.h[layer_num]
            logger.info(f"STEERING: Using transformer.h[{layer_num}]")
    elif hasattr(model, 'model'):
        logger.info("STEERING: Model has 'model' attribute")
        if hasattr(model.model, 'layers') and layer_num < len(model.model.layers):
            module = model.model.layers[layer_num]
            logger.info(f"STEERING: Using model.layers[{layer_num}]")
        elif hasattr(model.model, 'decoder') and hasattr(model.model.decoder, 'layers') and layer_num < len(model.model.decoder.layers):
            module = model.model.decoder.layers[layer_num]
            logger.info(f"STEERING: Using model.decoder.layers[{layer_num}]")
    elif hasattr(model, 'layers') and layer_num < len(model.layers):
        module = model.layers[layer_num]
        logger.info(f"STEERING: Using layers[{layer_num}]")
    
    if module is None:
        logger.error(f"STEERING: Could not find appropriate module for layer {layer_num}")
        logger.error("STEERING: Model structure not compatible with current hook installation logic")
        return []
    
    # Create and register hook
    hook = SteeringHook(manager, layer_num, tokenizer)
    handle = module.register_forward_hook(hook)
    
    # Return both hook object and handle for later removal
    hooks.append((hook, handle))
    
    logger.info(f"STEERING: Installed hook on layer {layer_num} successfully")
    
    return hooks

def remove_steering_hooks(hooks):
    """
    Remove steering hooks from a model.
    
    Args:
        hooks: List of (hook, handle) tuples
    """
    for _, handle in hooks:
        handle.remove()
    
    logger.info(f"STEERING: Removed {len(hooks)} hooks")
