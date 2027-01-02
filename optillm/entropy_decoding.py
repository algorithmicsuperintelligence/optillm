import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer
from typing import List, Tuple, Dict, Optional
import logging
import math

# Set up logging
logger = logging.getLogger(__name__)

# Device selection
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

logger.info(f"Using device: {device}")

LN_2 = 0.69314718056  # ln(2)
_INV_LN_2 = 1.0 / math.log(2.0)
_INV_LN_2_SQ = _INV_LN_2 * _INV_LN_2


def _varentropy_and_stats(
    logits: torch.Tensor, axis: int = -1
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute base-2 entropy, varentropy, and log-sum-exp with minimal full-vocab allocations."""
    can_inplace = not (torch.is_grad_enabled() and logits.requires_grad)
    log_probs = F.log_softmax(logits, dim=axis)
    # Extract logsumexp(logits) in O(B) before in-place reuse of log_probs.
    lse = (logits.narrow(axis, 0, 1) - log_probs.narrow(axis, 0, 1)).squeeze(axis)
    probs = torch.exp(log_probs)
    entropy_nats = -(probs * log_probs).sum(dim=axis)
    entropy = entropy_nats * _INV_LN_2

    if can_inplace:
        log_probs.add_(entropy_nats.unsqueeze(axis))
        log_probs.mul_(log_probs)
        probs.mul_(log_probs)
        varentropy = probs.sum(dim=axis) * _INV_LN_2_SQ
    else:
        diff = log_probs + entropy_nats.unsqueeze(axis)
        varentropy = (probs * (diff * diff)).sum(dim=axis) * _INV_LN_2_SQ

    return entropy, varentropy, lse


def calculate_varentropy_logsoftmax(logits: torch.Tensor, axis: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
    entropy, varentropy, _ = _varentropy_and_stats(logits, axis=axis)
    return entropy, varentropy


def calculate_attention_metrics(attention_weights: torch.Tensor) -> Dict[str, torch.Tensor]:
    attention_probs = attention_weights
    # Keep the logarithm floor representable for float16 attention.
    if attention_probs.dtype == torch.float16:
        attention_probs = attention_probs.float()

    can_inplace = not (torch.is_grad_enabled() and attention_probs.requires_grad)
    clamped = torch.clamp(attention_probs, 1e-10, 1.0)
    if can_inplace:
        torch.log(clamped, out=clamped)
        log_probs = clamped
    else:
        log_probs = torch.log(clamped)

    # Calculate entropy using a single clamp + log pass shared with interaction_strength
    attn_entropy = -(attention_probs * log_probs).sum(dim=-1) * _INV_LN_2

    # Calculate variance of entropy with unbiased=False to avoid df issues
    # Also add a check for singleton dimensions
    if attn_entropy.size(-1) > 1:
        attn_varentropy = torch.var(attn_entropy, dim=-1, unbiased=False)
    else:
        attn_varentropy = torch.zeros_like(attn_entropy)

    attn_varentropy = torch.nan_to_num(attn_varentropy, nan=0.0)

    mean_attention = torch.mean(attention_probs, dim=1)
    diff = attention_probs - mean_attention.unsqueeze(1)
    if can_inplace:
        diff.abs_()
        agreement = torch.mean(diff, dim=(1, 2))
        log_probs.abs_()
        interaction_strength = torch.mean(log_probs, dim=(1, 2, 3))
    else:
        agreement = torch.mean(torch.abs(diff), dim=(1, 2))
        interaction_strength = torch.mean(torch.abs(log_probs), dim=(1, 2, 3))

    return {
        "attn_entropy": torch.mean(attn_entropy),
        "attn_varentropy": torch.mean(attn_varentropy),
        "agreement": torch.mean(agreement),
        "interaction_strength": interaction_strength
    }


def _prepare_sampling_distribution(
    logits: torch.Tensor,
    temperature: float = 0.666,
    top_p: float = 0.90,
    top_k: int = 27,
    min_p: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the filtered top-k/top-p/min-p sampling distribution."""
    logit = logits[:, -1]
    probs = F.softmax(logit / temperature, dim=-1)
    k = min(top_k, probs.shape[-1])

    # Since probs >= 0, masking entries below min_p * p_max to 0 before topk is
    # identical to masking the descending top-k slice after topk, avoiding a
    # full-vocabulary masked_fill allocation.
    p_max = torch.max(probs, dim=-1, keepdim=True).values if min_p > 0.0 else None
    probs_sort, probs_idx = torch.topk(probs, k=k)
    if p_max is not None:
        probs_sort = probs_sort.masked_fill(probs_sort < (min_p * p_max), 0.0)

    # Nucleus over the top-k tokens in descending order: keep each token until
    # the probability of the tokens before it exceeds top_p, which always
    # keeps the most likely token and removes the least likely tail.
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort = probs_sort.masked_fill(probs_sum - probs_sort > top_p, 0.0)
    probs_sort = probs_sort / torch.sum(probs_sort, dim=-1, keepdim=True)
    return probs_sort, probs_idx


def _sample(logits: torch.Tensor, temperature=0.666, top_p=0.90, top_k=27, min_p: float = 0.0, generator: torch.Generator = None) -> torch.Tensor:
    bsz = logits.shape[0]
    probs_sort, probs_idx = _prepare_sampling_distribution(
        logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p
    )
    next_token = torch.multinomial(probs_sort, 1, generator=generator)
    next_token_g = torch.gather(probs_idx, -1, next_token.reshape(bsz, 1).to(torch.int64))
    return next_token_g.to(torch.int32)


def adaptive_sample(
    logits: torch.Tensor,
    metrics: Dict[str, torch.Tensor],
    gen_tokens: torch.Tensor,
    n_samples: int,
    base_temp: float = 0.666,
    base_top_p: float = 0.90,
    base_top_k: int = 40,
    base_min_p: float = 0.03,
    generator: torch.Generator = None,
    _lse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    logits_uncertainty = metrics["logits_entropy"] + metrics["logits_varentropy"]
    attn_uncertainty = metrics["attn_entropy"] + metrics["attn_varentropy"]
    agreement_val = metrics["agreement"].item()
    interaction_strength_val = metrics["interaction_strength"].item()

    temperature = base_temp * (1 + 0.3 * logits_uncertainty + 0.2 * attn_uncertainty - 0.2 * metrics["agreement"])
    top_p = torch.clamp(base_top_p * (1 + 0.1 * metrics["attn_varentropy"]), 0.1, 1.0)
    top_k = max(1, min(100, round(base_top_k * (1.0 + 0.3 * interaction_strength_val - 0.2 * agreement_val))))
    min_p = torch.clamp(base_min_p * (1 - 0.5 * logits_uncertainty), 0.01, 0.5)

    temp_val = temperature.item()
    top_p_val = top_p.item()
    min_p_val = min_p.item()

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"Adaptive sampling params: temp={temp_val:.3f}, top_p={top_p_val:.3f}, top_k={top_k}, min_p={min_p_val:.3f}")

    # Prepare the filtered distribution once and reuse it across all n_samples draws.
    probs_sort, probs_idx = _prepare_sampling_distribution(
        logits, temperature=temp_val, top_p=top_p_val, top_k=top_k, min_p=min_p_val
    )

    sampled_ranks = torch.cat(
        [torch.multinomial(probs_sort, 1, generator=generator) for _ in range(n_samples)],
        dim=-1,
    )
    sampled_token_ids = torch.gather(probs_idx, -1, sampled_ranks)

    # Score all candidate tokens with O(B) gather on the last-token log-probabilities.
    last_logits = logits[:, -1, :]
    if _lse is not None:
        sampled_logits = torch.gather(last_logits, -1, sampled_token_ids)
        lse_last = _lse[:, -1:] if _lse.ndim >= 2 else _lse
        log_probs_sum = (sampled_logits - lse_last).sum(dim=0)
    else:
        last_log_probs = F.log_softmax(last_logits, dim=-1)
        log_probs_sum = torch.gather(last_log_probs, -1, sampled_token_ids).sum(dim=0)

    confidence_score = (
        (1 - metrics["logits_entropy"]) * 0.1 +
        (1 - metrics["attn_entropy"]) * 0.2 +
        (1 - metrics["logits_varentropy"]) * 0.3 +
        (1 - metrics["attn_varentropy"]) * 0.4 +
        metrics["agreement"] * 0.5 +
        metrics["interaction_strength"] * 0.6
    )
    sample_scores = log_probs_sum + confidence_score
    best_sample_idx = torch.argmax(sample_scores)
    return sampled_token_ids[:, best_sample_idx:best_sample_idx + 1].to(torch.int32)


def entropy_decode(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.666,
    top_p: float = 0.90,
    top_k: int = 27,
    min_p: float = 0.03,
    generator: Optional[torch.Generator] = None
) -> str:
    model.to(device)
    logger.info("Starting entropy decoding")

    if generator is None:
        generator = torch.Generator(device=device).manual_seed(1337)

    if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template:
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        input_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        input_text += "\nassistant:"

    prompt_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    input_ids = prompt_ids
    bsz = prompt_ids.shape[0]
    prompt_len = prompt_ids.shape[1]
    attention_mask_buf = torch.ones((bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=device)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    generated_tokens = []
    last_token_id: Optional[int] = None
    past_key_values = None
    eos_token_id = tokenizer.eos_token_id
    cur_len = prompt_len
    debug_enabled = logger.isEnabledFor(logging.DEBUG)

    for step in range(max_new_tokens):
        if debug_enabled:
            logger.debug(f"Generation step: {step + 1}")
        with torch.no_grad():
            outputs = model(
                prompt_ids if past_key_values is None else input_ids,
                attention_mask=attention_mask_buf[:, :cur_len],
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=True,
            )

        logits = outputs.logits[:, -1:, :]
        attention_scores = outputs.attentions[-1]
        past_key_values = outputs.past_key_values

        entropy, varentropy, lse = _varentropy_and_stats(logits)
        attention_metrics = calculate_attention_metrics(attention_scores)
        metrics = {
            "logits_entropy": entropy,
            "logits_varentropy": varentropy,
            **attention_metrics
        }

        if debug_enabled:
            logger.debug(f"Metrics: entropy={entropy.item():.3f}, varentropy={varentropy.item():.3f}")

        if entropy < 0.1 and varentropy < 0.1:
            next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True).to(torch.int32)
            if debug_enabled:
                logger.debug("Using greedy sampling")
        elif entropy > 3.0 and varentropy < 0.1:
            if last_token_id != 2564:
                next_token = torch.tensor([[2564]], dtype=torch.int32, device=device)
                if debug_enabled:
                    logger.debug("Inserting clarification token")
            else:
                temp_adj = 1.3 + 0.2 * attention_metrics["attn_entropy"].item()
                next_token = _sample(logits, temperature=min(1.5, temperature * temp_adj), top_p=top_p, top_k=top_k, min_p=min_p, generator=generator)
                if debug_enabled:
                    logger.debug(f"Using adjusted temperature sampling: {temp_adj:.3f}")
        elif entropy < 5.0 and varentropy > 5.0:
            temp_adj = 1.2 + 0.3 * attention_metrics["interaction_strength"].item()
            top_k_adj = max(5, int(top_k * (1 + 0.5 * (1 - attention_metrics["agreement"].item()))))
            next_token = _sample(logits, temperature=min(1.5, temperature * temp_adj), top_p=top_p, top_k=top_k_adj, min_p=min_p, generator=generator)
            if debug_enabled:
                logger.debug(f"Using exploration sampling: temp={temp_adj:.3f}, top_k={top_k_adj}")
        elif entropy > 5.0 and varentropy > 5.0:
            temp_adj = 2.0 + 0.5 * attention_metrics["attn_varentropy"].item()
            top_p_adj = max(0.5, top_p - 0.2 * attention_metrics["attn_entropy"].item())
            next_token = _sample(logits, temperature=max(2.0, temperature * temp_adj), top_p=top_p_adj, top_k=top_k, min_p=min_p, generator=generator)
            if debug_enabled:
                logger.debug(f"Using high uncertainty sampling: temp={temp_adj:.3f}, top_p={top_p_adj:.3f}")
        else:
            next_token = adaptive_sample(
                logits,
                metrics,
                prompt_ids,
                n_samples=5,
                base_temp=temperature,
                base_top_p=top_p,
                base_top_k=top_k,
                base_min_p=min_p,
                generator=generator,
                _lse=lse,
            )
            if debug_enabled:
                logger.debug("Using adaptive sampling")

        next_token_id = next_token.item()
        generated_tokens.append(next_token_id)
        last_token_id = next_token_id
        input_ids = next_token.to(dtype=prompt_ids.dtype)
        cur_len += 1

        if debug_enabled:
            logger.debug(f"Generated token: {tokenizer.decode([next_token_id])}")

        if next_token_id == eos_token_id:
            logger.info("Reached stop token. Ending generation.")
            break

    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    logger.info("Finished entropy decoding")
    logger.info(f"Generated text: {generated_text}")

    return generated_text

# Usage example
# from transformers import AutoModelForCausalLM, AutoTokenizer

# model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager")
# tokenizer = AutoTokenizer.from_pretrained(model_name)

# messages = [
#     {"role": "user", "content": "In a dance class of 20 students, 20% enrolled in contemporary dance, 25% of the remaining enrolled in jazz dance, and the rest enrolled in hip-hop dance. What percentage of the entire students enrolled in hip-hop dance?"}
# ]

# logging.info("Starting entropy decoding process")
# result = entropy_decode(model, tokenizer, messages)
# print(f"Entropy Decoding Result:\n{result}")
# logging.info("Entropy decoding process completed")