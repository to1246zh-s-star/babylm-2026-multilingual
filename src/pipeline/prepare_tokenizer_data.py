"""
Data Curation Pipeline for the BabyBabelLM Multilingual Dataset.

This module extracts a representative sub-corpus from the BabyBabelLM repositories
to train the tokenization model. It strictly adheres to the BabyLM 2026 Multilingual 
Track guidelines by implementing a byte-premium calibration mechanism. This ensures 
that the sampling quota for each language is morphologically and orthographically 
adjusted, maintaining fair representational parity across English, Dutch, and Chinese.

Author: Your Team Name
Date: 2026
"""

import os
import logging
from typing import Dict, Tuple
from datasets import load_dataset
from huggingface_hub import login

# -----------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

def prepare_tokenizer_corpus(
    output_path: str = "data/tokenizer_train_sample.txt", 
    target_total_chars: int = 15_000_000
) -> None:
    """
    Extracts a byte-premium calibrated sub-corpus using stream-based processing.

    By leveraging HuggingFace's streaming API, this function circumvents local 
    memory constraints (OOM errors) while aggregating a statistically significant 
    sample for Byte-Pair Encoding (BPE) rule induction.

    Args:
        output_path (str): The destination filepath for the aggregated corpus.
        target_total_chars (int): The heuristic threshold for total characters 
                                  to extract across all designated languages.
    """
    logger.info("Initializing HuggingFace Hub connection via streaming protocol...")
    
    # Authenticate via HuggingFace Hub to access community datasets
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
    else:
        logger.warning("HF_TOKEN environment variable not detected. Proceeding with public access...")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Repository mapping and official Byte Premium multipliers for calibration
    # Multipliers: English (1.0), Dutch (1.0516), Chinese (0.9894)
    lang_repos: Dict[str, Tuple[str, float]] = {
        "English": ("BabyLM-community/babylm-eng", 1.0),
        "Dutch":   ("BabyLM-community/babylm-nld", 1.0516),
        "Chinese": ("BabyLM-community/babylm-zho", 0.9894),
    }
    
    # Compute the baseline quota prior to byte-premium calibration
    base_quota = target_total_chars / len(lang_repos)
    
    with open(output_path, "w", encoding="utf-8") as out_file:
        for lang_name, (repo_id, premium) in lang_repos.items():
            # Apply morphological calibration to determine the exact character quota
            lang_quota = int(base_quota * premium)
            logger.info(f"Streaming {lang_name} ({repo_id}) - Calibrated target chars: {lang_quota:,}")
            
            try:
                # Initialize lazy loading iterator
                dataset = load_dataset(repo_id, split="train", streaming=True,token=True)
                current_chars = 0
                
                for item in dataset:
                    text: str = item.get("text", "").strip()
                    if text:
                        out_file.write(text + "\n")
                        current_chars += len(text)
                        
                    # Terminate streaming upon satisfying the calibrated quota
                    if current_chars >= lang_quota:
                        break
                        
                logger.info(f"Successfully sampled {current_chars:,} characters for {lang_name}.")
            except Exception as e:
                logger.error(f"Data streaming failed for {lang_name}. Exception: {e}")

    logger.info(f"Corpus extraction finalized. Output tensor-ready text at: {output_path}")

if __name__ == "__main__":
    prepare_tokenizer_corpus()