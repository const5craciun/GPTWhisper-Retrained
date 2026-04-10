import torch
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from typing import Dict, Any, Tuple
import pandas as pd
import re
from num2words import num2words
from project_utils.config import EvaluationConfig

def setup_whisper_components(model_path: str, language: str = "da", task: str = "transcribe"):
    """Set up Whisper components with proper configuration."""
    processor = WhisperProcessor.from_pretrained(model_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    
    # Configure generation settings
    model.generation_config.language = language
    model.generation_config.task = task
    
    # Don't set forced_decoder_ids at all when using transcribe task
    # This eliminates the warning about task conflict
    if task != "transcribe":
        model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
            language=language, 
            task=task
        )
    else:
        model.generation_config.forced_decoder_ids = None
    
    # Update generation config to use legacy cache format
    model.generation_config.return_legacy_cache = True
    
    return model, processor

def analyze_error_patterns(predictions: list, references: list) -> Tuple[Dict[str, Dict[str, float]], list]:
    """Analyze errors based on utterance length and calculate per-utterance metrics."""
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")
    
    length_bins = defaultdict(list)
    per_utterance_metrics = []
    
    for pred, ref in zip(predictions, references):
        # Calculate metrics per utterance
        wer = wer_metric.compute(predictions=[pred], references=[ref]) * 100
        cer = cer_metric.compute(predictions=[pred], references=[ref]) * 100
        
        # Categorize by reference length
        ref_words = len(ref.split())
        length_category = 'short' if ref_words < 5 else 'medium' if ref_words < 15 else 'long'
        length_bins[length_category].append({
            'wer': wer, 
            'cer': cer, 
            'length': ref_words,
            'prediction': pred,
            'reference': ref
        })
        
        per_utterance_metrics.append({
            'wer': wer,
            'cer': cer,
            'ref_length': ref_words,
            'reference': ref,
            'prediction': pred
        })
    
    # Calculate statistics per length category
    length_stats = {}
    categories = ['short', 'medium', 'long']
    
    for category in categories:
        values = length_bins[category]
        if values:
            length_stats[category] = {
                'avg_wer': np.mean([x['wer'] for x in values]),
                'avg_cer': np.mean([x['cer'] for x in values]),
                'std_wer': np.std([x['wer'] for x in values]) if len(values) > 1 else 0,
                'median_wer': np.median([x['wer'] for x in values]),
                'count': len(values),
                'examples': values[:3]
            }
        else:
            length_stats[category] = {
                'avg_wer': 0,
                'avg_cer': 0,
                'std_wer': 0,
                'median_wer': 0,
                'count': 0,
                'examples': []
            }
    
    return length_stats, per_utterance_metrics

def visualize_results(base_metrics: Tuple, finetuned_metrics: Tuple, save_path: str):
    """Create comprehensive visualizations comparing model performance."""
    fig = plt.figure(figsize=(20, 15))
    
    # 1. WER by utterance length category
    ax1 = plt.subplot(231)
    categories = list(base_metrics[0].keys())
    base_wer = [base_metrics[0][cat]['avg_wer'] for cat in categories]
    finetuned_wer = [finetuned_metrics[0][cat]['avg_wer'] for cat in categories]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax1.bar(x - width/2, base_wer, width, label='Base Model', color='lightcoral')
    ax1.bar(x + width/2, finetuned_wer, width, label='Fine-tuned', color='lightgreen')
    ax1.set_ylabel('WER (%)')
    ax1.set_title('WER by Utterance Length')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend()
    
    # 2. WER distribution
    ax2 = plt.subplot(232)
    base_wers = [x['wer'] for x in base_metrics[1]]
    finetuned_wers = [x['wer'] for x in finetuned_metrics[1]]
    
    sns.kdeplot(data=base_wers, label='Base Model', ax=ax2, color='lightcoral')
    sns.kdeplot(data=finetuned_wers, label='Fine-tuned', ax=ax2, color='lightgreen')
    ax2.set_xlabel('WER (%)')
    ax2.set_title('WER Distribution')
    ax2.legend()
    
    # 3. WER vs Utterance Length scatter
    ax3 = plt.subplot(233)
    ax3.scatter([x['ref_length'] for x in base_metrics[1]], 
                [x['wer'] for x in base_metrics[1]], 
                alpha=0.5, label='Base Model', color='lightcoral')
    ax3.scatter([x['ref_length'] for x in finetuned_metrics[1]], 
                [x['wer'] for x in finetuned_metrics[1]], 
                alpha=0.5, label='Fine-tuned', color='lightgreen')
    ax3.set_xlabel('Utterance Length (words)')
    ax3.set_ylabel('WER (%)')
    ax3.set_title('WER vs Utterance Length')
    ax3.legend()
    
    # 4. CER Analysis
    ax4 = plt.subplot(234)
    base_cers = [x['cer'] for x in base_metrics[1]]
    finetuned_cers = [x['cer'] for x in finetuned_metrics[1]]
    
    sns.kdeplot(data=base_cers, label='Base Model', ax=ax4, color='lightcoral')
    sns.kdeplot(data=finetuned_cers, label='Fine-tuned', ax=ax4, color='lightgreen')
    ax4.set_xlabel('CER (%)')
    ax4.set_title('CER Distribution')
    ax4.legend()
    
    # 5. WER improvement histogram
    ax5 = plt.subplot(235)
    improvements = [b['wer'] - f['wer'] for b, f in zip(base_metrics[1], finetuned_metrics[1])]
    ax5.hist(improvements, bins=30, color='skyblue')
    ax5.axvline(x=np.mean(improvements), color='r', linestyle='--', label=f'Mean: {np.mean(improvements):.2f}%')
    ax5.set_xlabel('WER Improvement (%)')
    ax5.set_title('Distribution of WER Improvements\n(Positive = Improvement)')
    ax5.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def analyze_improvements(base_metrics: list, finetuned_metrics: list) -> Dict[str, Any]:
    """Analyze where and how the model improved or deteriorated."""
    improvements = []
    
    for base, finetuned in zip(base_metrics, finetuned_metrics):
        improvement_dict = {
            'reference': base['reference'],
            'base_pred': base['prediction'],
            'finetuned_pred': finetuned['prediction'],
            'base_wer': base['wer'],
            'finetuned_wer': finetuned['wer'],
            'improvement': base['wer'] - finetuned['wer'],  # Calculate improvement
            'ref_length': base['ref_length']
        }
        improvements.append(improvement_dict)
    
    # Convert to DataFrame for easier analysis
    df = pd.DataFrame(improvements)
    
    # Find best and worst cases
    best_improvements = df.nlargest(5, 'improvement')[
        ['reference', 'base_pred', 'finetuned_pred', 'improvement', 'base_wer', 'finetuned_wer']
    ].to_dict('records')
    
    worst_cases = df.nsmallest(5, 'improvement')[
        ['reference', 'base_pred', 'finetuned_pred', 'improvement', 'base_wer', 'finetuned_wer']
    ].to_dict('records')
    
    # Calculate statistics
    stats = {
        'mean_improvement': df['improvement'].mean(),
        'median_improvement': df['improvement'].median(),
        'std_improvement': df['improvement'].std(),
        'percent_improved': (df['improvement'] > 0).mean() * 100,
        'best_improvements': best_improvements,
        'worst_cases': worst_cases
    }
    
    return stats

# Pre-compute mappings at module level
DANISH_BASE_NUMBERS = {}
# Numbers 0-99
for i in range(100):
    word = num2words(i, lang='dk').lower()
    word = word.replace('-', ' ')
    word = word.replace(' og ', ' ')
    parts = word.split()
    for part in parts:
        DANISH_BASE_NUMBERS[part] = i  # Store as integer for calculations

# Common magnitude words with their values
MAGNITUDE_MAP = {
    'hundrede': 100,
    'tusind': 1000,
    'tusinde': 1000,
    'million': 1000000,
    'millioner': 1000000,
    'milliard': 1000000000,
    'milliarder': 1000000000
}

def normalize_text(text: str) -> str:
    """Normalize text for ASR evaluation."""
    # Convert to lowercase
    text = text.lower()
    text = text.replace('-', ' ')
    text = text.replace(' og ', ' ')
    
    # Process text in chunks to handle compound numbers
    words = text.split()
    i = 0
    result_words = []
    
    while i < len(words):
        # Try to process as number
        current_number = 0
        number_length = 0
        
        # Look ahead for compound number parts
        j = i
        while j < len(words):
            word = words[j]
            if word in DANISH_BASE_NUMBERS:
                current_number += DANISH_BASE_NUMBERS[word]
                number_length += 1
            elif word in MAGNITUDE_MAP:
                if current_number == 0:
                    current_number = 1
                current_number *= MAGNITUDE_MAP[word]
                number_length += 1
            else:
                break
            j += 1
        
        # If we found a number, add it and skip the processed words
        if number_length > 0:
            result_words.append(str(current_number))
            i += number_length
        else:
            result_words.append(words[i])
            i += 1
    
    text = ' '.join(result_words)
    
    # Keep Danish characters
    danish_chars = set('æøåéèêëāăąàáâãäçìíîïñòóôõöùúûüýÿ')
    
    # Remove punctuation but keep Danish characters and spaces
    text = ''.join(c for c in text if c.isalnum() or c.isspace() or c in danish_chars)
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    return text

def preprocess_audio(audio_array: np.ndarray, sampling_rate: int = 16000, max_length: float = 30.0) -> np.ndarray:
    """Preprocess audio before feeding to Whisper."""
    # Check audio length
    audio_length = len(audio_array) / sampling_rate
    if audio_length > max_length:
        max_samples = int(max_length * sampling_rate)
        audio_array = audio_array[:max_samples]
    
    # Normalize audio
    if audio_array.size > 0:
        audio_array = audio_array / np.max(np.abs(audio_array))
    
    # Ensure correct sampling rate
    if sampling_rate != 16000:
        from scipy import signal
        audio_array = signal.resample(audio_array, 
                                    int(len(audio_array) * 16000 / sampling_rate))
    
    return audio_array

def analyze_prediction_samples(predictions, references, n_samples=5):
    """Debug function to analyze specific predictions"""
    print("\nDetailed Analysis of Random Samples:")
    print("="*80)
    
    indices = np.random.choice(len(predictions), min(n_samples, len(predictions)), replace=False)
    
    for idx in indices:
        print(f"\nSample {idx}:")
        print(f"Reference  : {references[idx]}")
        print(f"Prediction : {predictions[idx]}")
        print(f"Ref words  : {len(references[idx].split())}")
        print(f"Pred words : {len(predictions[idx].split())}")
        
        wer = evaluate.load("wer").compute(
            predictions=[predictions[idx]], 
            references=[references[idx]]
        ) * 100
        print(f"WER       : {wer:.2f}%")

def clean_whisper_output(text: str) -> str:
    """Clean up Whisper output text."""
    # Remove common Whisper artifacts
    artifacts = [
        "startoftranscript",
        "endoftext",
        "transcribenotimestamps",
        "notranscribe",
        "timestamps",
        "translate",
        "transcribe"
    ]
    
    text = text.lower()
    
    for artifact in artifacts:
        text = text.replace(artifact, "")
    
    # Clean up any remaining markup-like elements
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\(.*?\)', '', text)
    
    # Clean up whitespace
    text = ' '.join(text.split())
    
    return text.strip()

def process_batch(items, processor, model, config, device):
    """Process a batch of audio samples with proper attention mask handling."""
    try:
        # Pre-allocate lists
        audio_arrays = []
        batch_refs = []
        
        # Get max length for padding
        max_length = 0
        for item in items:
            audio_array = np.array(item['audio']['array'])
            processed_audio = preprocess_audio(
                audio_array,
                sampling_rate=item['audio']['sampling_rate'],
                max_length=config.max_audio_length
            )
            max_length = max(max_length, len(processed_audio))
            audio_arrays.append(processed_audio)
            batch_refs.append(normalize_text(item["sentence"]))
        
        # Create attention masks
        attention_masks = []
        padded_arrays = []
        
        # Pad arrays and create attention masks
        for audio in audio_arrays:
            padding_length = max_length - len(audio)
            if padding_length > 0:
                padded_audio = np.pad(audio, (0, padding_length), 'constant')
            else:
                padded_audio = audio
            padded_arrays.append(padded_audio)
            # Create attention mask (1 for real values, 0 for padding)
            attention_masks.append([1] * len(audio) + [0] * padding_length)
        
        # Clear memory before major operations
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        
        # Process all inputs
        inputs = processor(
            padded_arrays,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        
        # Add attention mask
        inputs['attention_mask'] = torch.tensor(attention_masks, dtype=torch.long)
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                input_features=inputs['input_features'],
                attention_mask=inputs['attention_mask'],
                return_dict_in_generate=True,
                output_attentions=False,
                output_hidden_states=False,
                no_repeat_ngram_size=3,
                max_new_tokens=225,
                do_sample=False,
                num_beams=5,
                length_penalty=1.0,
                early_stopping=True,
                return_legacy_cache=True  # Added to handle the cache warning
            )
        
        predictions = processor.batch_decode(
            outputs.sequences,
            skip_special_tokens=True
        )
        
        # Clear tensors and cache
        del inputs, outputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        
        return [clean_whisper_output(normalize_text(pred)) for pred in predictions], batch_refs
        
    except Exception as e:
        print(f"Error during batch processing: {str(e)}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        return [], []

def compare_asr_models(config: EvaluationConfig):
    """Compare ASR models performance."""
    # Device setup - prioritize CUDA -> MPS -> CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        torch.mps.empty_cache()
        print("Using Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    try:
        # Load models
        print("Loading base model...")
        base_model, base_processor = setup_whisper_components(
            config.base_model_path,
            language=config.language,
            task=config.task
        )
        base_model = base_model.to(device)  # Move to device after loading
        base_model.eval()
        
        # Clear GPU memory after loading first model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        
        print("Loading fine-tuned model...")
        finetuned_model, finetuned_processor = setup_whisper_components(
            config.finetuned_model_path,
            language=config.language,
            task=config.task
        )
        finetuned_model = finetuned_model.to(device)
        finetuned_model.eval()
        
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        
        # Load dataset
        print("Loading dataset...")
        test_dataset = load_dataset(
            config.dataset_name,
            config.dataset_config,
            split=config.dataset_split,
            trust_remote_code=True
        )
        if config.num_samples:
            test_dataset = test_dataset.select(range(config.num_samples))
        test_dataset = test_dataset.cast_column("audio", Audio(sampling_rate=16000))
        
        # Initialize storage
        base_predictions = []
        finetuned_predictions = []
        references = []
        
        # Process dataset
        print("\nProcessing dataset...")
        for i in tqdm(range(0, len(test_dataset), config.batch_size)):
            try:
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                
                batch_end = min(i + config.batch_size, len(test_dataset))
                batch_items = [test_dataset[j] for j in range(i, batch_end)]
                
                # Process with base model
                base_preds, batch_refs = process_batch(
                    batch_items,
                    base_processor,
                    base_model,
                    config,
                    device
                )
                
                if base_preds:
                    base_predictions.extend(base_preds)
                    references.extend(batch_refs)
                
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                
                # Process with finetuned model
                finetuned_preds, _ = process_batch(
                    batch_items,
                    finetuned_processor,
                    finetuned_model,
                    config,
                    device
                )
                
                if finetuned_preds:
                    finetuned_predictions.extend(finetuned_preds)
                
            except Exception as e:
                print(f"Error processing batch {i//config.batch_size}: {str(e)}")
                continue
        
        # Verify predictions
        if not base_predictions or not finetuned_predictions:
            raise ValueError("No predictions generated")
        
        # Calculate metrics
        wer_metric = evaluate.load("wer")
        cer_metric = evaluate.load("cer")
        
        results = {
            "base_model": {
                "wer": wer_metric.compute(predictions=base_predictions, references=references) * 100,
                "cer": cer_metric.compute(predictions=base_predictions, references=references) * 100
            },
            "finetuned": {
                "wer": wer_metric.compute(predictions=finetuned_predictions, references=references) * 100,
                "cer": cer_metric.compute(predictions=finetuned_predictions, references=references) * 100
            }
        }
        
        # Analyze error patterns
        print("\nAnalyzing error patterns...")
        base_patterns = analyze_error_patterns(base_predictions, references)
        finetuned_patterns = analyze_error_patterns(finetuned_predictions, references)
        
        # Analyze improvements
        improvement_analysis = analyze_improvements(base_patterns[1], finetuned_patterns[1])
        
        # Create visualizations
        print("Creating visualizations...")
        visualize_results(base_patterns, finetuned_patterns, config.save_plot_path)
        
        # Print comprehensive results
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        print("\nOverall Metrics:")
        print(f"Base Model     - WER: {results['base_model']['wer']:.2f}% | CER: {results['base_model']['cer']:.2f}%")
        print(f"Fine-tuned     - WER: {results['finetuned']['wer']:.2f}% | CER: {results['finetuned']['cer']:.2f}%")
        print(f"Improvement    - WER: {results['base_model']['wer'] - results['finetuned']['wer']:.2f}% | "
              f"CER: {results['base_model']['cer'] - results['finetuned']['cer']:.2f}%")
        
        print("\nAnalysis by Utterance Length:")
        for category in ['short', 'medium', 'long']:
            print(f"\n{category.title()} utterances:")
            if base_patterns[0][category]['count'] > 0:
                print(f"Base Model     - WER: {base_patterns[0][category]['avg_wer']:.2f}% ± "
                      f"{base_patterns[0][category]['std_wer']:.2f}% (n={base_patterns[0][category]['count']})")
                print(f"Fine-tuned     - WER: {finetuned_patterns[0][category]['avg_wer']:.2f}% ± "
                      f"{finetuned_patterns[0][category]['std_wer']:.2f}%")
            else:
                print("No samples in this category")
        
        print("\nImprovement Analysis:")
        print(f"Mean Improvement: {improvement_analysis['mean_improvement']:.2f}%")
        print(f"Median Improvement: {improvement_analysis['median_improvement']:.2f}%")
        print(f"Percentage of Samples Improved: {improvement_analysis['percent_improved']:.1f}%")
        
        print("\nBest Improvements:")
        for i, case in enumerate(improvement_analysis['best_improvements'][:3], 1):
            print(f"\n{i}. Improvement: {case['improvement']:.2f}%")
            print(f"Reference: {case['reference']}")
            print(f"Base Model: {case['base_pred']}")
            print(f"Fine-tuned: {case['finetuned_pred']}")
        
        print("\nWorst Cases:")
        for i, case in enumerate(improvement_analysis['worst_cases'][:3], 1):
            print(f"\n{i}. Deterioration: {-case['improvement']:.2f}%")
            print(f"Reference: {case['reference']}")
            print(f"Base Model: {case['base_pred']}")
            print(f"Fine-tuned: {case['finetuned_pred']}")
        
        # Clean up
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        
        return results, base_patterns, finetuned_patterns, improvement_analysis
    
    except Exception as e:
        print(f"\nError in compare_asr_models: {str(e)}")
        import traceback
        traceback.print_exc()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return None, None, None, None


# sanity_check_language
def sanity_check_languages(eval_config, ask=False):
    if eval_config.dataset_config != eval_config.language:
        print(f"WARNING: The dataset language {eval_config.dataset_config} does not match the model language ({eval_config.language}). If this is on purpose, ignore.") 
        if ask:
            c = input("Continue ? (y/n)")
            if c.lower() == "y":
                pass
            else:
                raise Exception("Cancelled")
        else:
            return