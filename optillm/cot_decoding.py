import math
from typing import Dict, List, Sequence, Tuple, Union
import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def _step_confidence_delta(token_logits: torch.Tensor) -> float:
    """
    Compute top1_prob - top2_prob from raw logits using the exact identity:
        p_(1) - p_(2) = -exp(z_(1) - lse) * expm1(z_(2) - z_(1))
    which avoids materializing a full-vocabulary softmax tensor and avoids
    catastrophic cancellation when z_(1) ~= z_(2).
    """
    vocab_size = token_logits.size(-1)
    if vocab_size <= 1:
        return 1.0

    row = token_logits[-1] if token_logits.ndim >= 2 else token_logits

    if (
        row.device.type == "cpu"
        and row.is_contiguous()
        and row.dtype in (torch.float32, torch.float64)
    ):
        arr = row.numpy()
        z2, z1 = np.partition(arr, vocab_size - 2)[vocab_size - 2:].tolist()
        lse = torch.logsumexp(row, dim=-1).item()
    else:
        z1_t, idx1 = row.max(dim=-1, keepdim=True)
        masked = row.clone()
        masked.scatter_(-1, idx1, float("-inf"))
        z2_t = masked.max(dim=-1).values
        lse = torch.logsumexp(row, dim=-1).item()
        z1 = z1_t.item()
        z2 = z2_t.item()

    return -math.exp(z1 - lse) * math.expm1(z2 - z1)


def calculate_confidence(
    logits: Union[Sequence[torch.Tensor], torch.Tensor],
    answer_ids: torch.Tensor,
) -> float:
    """
    Calculate the confidence score (Δ) as specified in the paper.

    Args:
        logits: Sequence of logits tensors for each decoding step (or stacked tensor)
        answer_ids: Tensor of token ids for the answer

    Returns:
        Confidence score (Δ)
    """
    num_steps = min(len(logits), len(answer_ids))
    if num_steps == 0:
        return 0.0

    confidence_sum = 0.0
    with torch.no_grad():
        for t in range(num_steps):
            confidence_sum += _step_confidence_delta(logits[t])

    return confidence_sum / num_steps


def aggregate_paths_based_on_scores(paths: List[Tuple[str, float]]) -> Tuple[str, float]:
    """Aggregate multiple paths based on their confidence scores."""
    if not paths:
        return "", 0.0
    answer_scores = {}
    best_answer = ""
    best_score = float("-inf")
    for answer, delta in paths:
        score = answer_scores.get(answer, 0.0) + delta
        answer_scores[answer] = score
        if score > best_score:
            best_score = score
            best_answer = answer
    return best_answer, answer_scores[best_answer]


def cot_decode(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    messages: List[Dict[str, str]],
    k: int = 10,
    num_beams: int = 1,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    early_stopping: bool = False,
    aggregate_paths: bool = False,
) -> Tuple[str, float]:
    """
    Implement CoT-decoding for a given chat input.

    Args:
        model: The Hugging Face transformer model.
        tokenizer: The associated tokenizer.
        messages: List of chat messages in the format [{"role": "user", "content": "..."}]
        k: The number of alternative tokens to consider at the first step.
        num_beams: Number of beams for beam search.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature.
        top_p: Nucleus sampling probability.
        repetition_penalty: Repetition penalty factor.
        length_penalty: Length penalty factor.
        no_repeat_ngram_size: Size of n-grams to avoid repeating.
        early_stopping: Whether to stop generation when all beams are finished.
        aggregate_paths: Whether to aggregate multiple paths.

    Returns:
        A tuple containing the best path (or aggregated result) and its confidence score.
    """
    device = get_device()
    model.to(device)

    # Use the chat template to format the input
    if getattr(tokenizer, "chat_template", None):
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # Fallback for tokenizers without chat templates
        input_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        input_text += "\nassistant:"

    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    attention_mask = torch.ones_like(input_ids).to(device)

    # Set pad_token_id if it's not set
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Get the top-k tokens for the first decoding step
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        first_token_logits = outputs.logits[0, -1, :]
        k_eff = min(k, first_token_logits.size(-1))
        if k_eff <= 0:
            return "", 0.0
        _, top_k_indices = torch.topk(first_token_logits, k_eff)

    prompt_len = input_ids.size(1)
    extended_mask = torch.cat(
        [attention_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=-1
    )

    paths = []
    for idx in top_k_indices:
        # Generate sequence starting with the selected token
        start_ids = torch.cat([input_ids, idx.view(1, 1)], dim=-1)

        output = model.generate(
            start_ids,
            attention_mask=extended_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=early_stopping,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )

        generated_sequence = output.sequences[0]
        answer_ids = generated_sequence[prompt_len:]
        answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True)

        # Calculate confidence score (Δ)
        confidence = calculate_confidence(output.scores, answer_ids)
        paths.append((answer_text, confidence))

    if not paths:
        return "", 0.0
    if aggregate_paths:
        return aggregate_paths_based_on_scores(paths)
    return max(paths, key=lambda x: x[1])
    
# Usage example
# from transformers import AutoModelForCausalLM, AutoTokenizer

# model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager")
# tokenizer = AutoTokenizer.from_pretrained(model_name)

# messages = [
#     {"role": "user", "content": "In a dance class of 20 students, 20% enrolled in contemporary dance, 25% of the remaining enrolled in jazz dance, and the rest enrolled in hip-hop dance. What percentage of the entire students enrolled in hip-hop dance?"}
# ]

# # Generate the response using CoT decoding
# print(f"Using device: {get_device()}")
# result, confidence = cot_decode(model, tokenizer, messages, aggregate_paths=True, max_new_tokens=512)
# print(f"CoT Decoding:\n {result}")