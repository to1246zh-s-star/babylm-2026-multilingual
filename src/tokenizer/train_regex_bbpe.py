"""
Architecture Definition for the Regex-Guided Byte-Level BPE (BBPE) Tokenizer.

This module outlines a custom tokenization heuristic designed to mitigate 
cross-lingual token pollution (i.e., 'toxic tokens'). By introducing a strict 
regular expression constraint during the pre-tokenization phase, it enforces 
physical isolation between logographic scripts (e.g., Han characters) and 
alphabetic scripts (e.g., Latin). This ensures optimal allocation of the 
vocabulary embedding space for low-parameter multilingual language models.

Author: Your Team Name
Date: 2026
"""

import logging
from typing import Tuple
from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, trainers, processors

# -----------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

def build_regex_bbpe_tokenizer(vocab_size: int = 16000) -> Tuple[Tokenizer, trainers.BpeTrainer]:
    """
    Constructs the Regex-Guided BBPE tokenizer instance and its corresponding trainer.

    Args:
        vocab_size (int): The constrained vocabulary capacity, optimized for 
                          sub-100M parameter models to reduce embedding matrix overhead.

    Returns:
        Tuple[Tokenizer, trainers.BpeTrainer]: The tokenizer pipeline and training module.
    """
    logger.info(f"Instantiating Regex-Guided BBPE architecture (Target Vocab Size: {vocab_size})")
    
    # Initialize the foundational BPE model
    tokenizer = Tokenizer(models.BPE())
    
    # Core Innovation: Morphological Isolation Regex
    # \p{Han}: Isolates Chinese logograms
    # \p{L}+: Isolates continuous Latin alphabetic sequences
    # \p{N}+: Isolates numerical sequences
    # [^\s\p{L}\p{N}\p{Han}]+: Captures orthogonal symbols and punctuation
    # \s+(?!\S)|\s+: Preserves whitespace fidelity
    isolation_regex = Regex(r""" ?\p{Han}| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}\p{Han}]+|\s+(?!\S)|\s+""")
    
    # Construct the pre-tokenization sequence
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(isolation_regex, behavior="isolated"),
        # Disable default regex behavior to strictly enforce the custom isolation heuristic
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False) 
    ])
    
    # Define control tokens for architectural compatibility (e.g., RoBERTa/Llama variants)
    special_tokens = ["<unk>", "<s>", "</s>", "<pad>", "<sep>", "<cls>"]
    
    # Configure the statistical BPE trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    
    # Attach decoding and post-processing modules for string reconstruction
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    
    return tokenizer, trainer

if __name__ == "__main__":
    # Empirical Validation / Sanity Check
    tokenizer, trainer = build_regex_bbpe_tokenizer(vocab_size=16000)
    
    logger.info("\n--- Empirical Validation: Pre-tokenization Isolation ---")
    test_sequence = "BabyLM比赛2026 demands excellent multi-lingual能力!"
    
    # Execute the pre-tokenizer to verify structural integrity of the isolation logic
    pre_tokenized_output = tokenizer.pre_tokenizer.pre_tokenize_str(test_sequence)
    
    logger.info(f"Input Sequence: '{test_sequence}'")
    logger.info("Pre-tokenized Output (Verifying script isolation):")
    for token, offset in pre_tokenized_output:
        logger.info(f"  -> '{token}'")