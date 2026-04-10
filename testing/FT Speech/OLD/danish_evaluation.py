import sys
import os
from datasets import load_dataset, Audio
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import pickle
import warnings

warnings.filterwarnings("ignore", message="You have passed task=transcribe")
warnings.filterwarnings("ignore", message="From v4.47 onwards")

# Import our modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from project_utils import config, eda, utils

# Set up visual styling
plt.style.use('default')
sns.set_theme()

# Create config instance with detailed parameters
eval_config = config.EvaluationConfig(
    base_model_path="openai/whisper-small",
    finetuned_model_path="cbc/whisper-small-ftspeech",
    batch_size=8,    # Can be increased for faster processing
    max_audio_length=30.0,  # Maximum audio length in seconds
    dataset_name="alexandrainst/ftspeech",
    dataset_config="default",
    dataset_split="test_other",
    language="da",
    num_samples=2500
)

utils.sanity_check_languages(eval_config)

# Display configuration details
print("Evaluation Configuration:")
print(f"Base Model: {config.get_model_name(eval_config.base_model_path)}")
print(f"Fine-tuned Model: {config.get_model_name(eval_config.finetuned_model_path)}")
print(f"Number of samples: {eval_config.num_samples}")
print(f"Batch size: {eval_config.batch_size}")
print(f"Max audio length: {eval_config.max_audio_length} seconds")
print(f"Dataset: {eval_config.dataset_name}/{eval_config.dataset_config}")

try:  
    # Load and Prepare Dataset with progress
    print("\nLoading dataset...")
    test_dataset = load_dataset(
        eval_config.dataset_name,
        eval_config.dataset_config,
        split=eval_config.dataset_split,
        trust_remote_code=True
    )
    print(f"Full dataset size: {len(test_dataset)}")
    print(f"Available fields: {list(test_dataset.features.keys())}")  # Add this to debug
    
    if eval_config.num_samples:
        print(f"\nSelecting {eval_config.num_samples} samples...")
        test_dataset = test_dataset.select(range(eval_config.num_samples))
        print(f"Selected dataset size: {len(test_dataset)}")

    # Cast audio column to proper format
    test_dataset = test_dataset.cast_column("audio", Audio(sampling_rate=16000))

    # Dataset Examination
    print("\nDataset Overview and Characteristics:")
    print("=" * 50)
    eda.examine_dataset(test_dataset)

    # Plot dataset distributions
    print("\nGenerating dataset distribution plots...")
    eda.plot_dataset_distributions(test_dataset)
    plt.savefig('dataset_distributions.png')
    plt.close()

    # Model Comparison
    print("\nStarting model comparison...")
    results, base_patterns, finetuned_patterns, improvement_analysis = utils.compare_asr_models(eval_config)

    if results is None:
        raise ValueError("Model comparison failed to produce results")

    # Detailed Analysis
    print("\nDetailed Error Analysis")
    print("=" * 50)

    # Best improvements analysis
    print("\n1. Best Improvements:")
    for i, case in enumerate(improvement_analysis['best_improvements'][:3], 1):
        print(f"\nExample {i} (Improvement: {case['improvement']:.2f}%)")
        print(f"Reference: {case['reference']}")
        print(f"Base Model: {case['base_pred']}")
        print(f"Fine-tuned: {case['finetuned_pred']}")
        
        # Additional analysis of what improved
        print("\nImprovement Analysis:")
        base_words = set(case['base_pred'].split())
        ft_words = set(case['finetuned_pred'].split())
        ref_words = set(case['reference'].split())
        
        print(f"Words correctly added: {ft_words.intersection(ref_words) - base_words.intersection(ref_words)}")
        print(f"Incorrect words removed: {base_words - ft_words - ref_words}")

    # Worst cases analysis
    print("\n2. Worst Cases:")
    for i, case in enumerate(improvement_analysis['worst_cases'][:3], 1):
        print(f"\nExample {i} (Deterioration: {-case['improvement']:.2f}%)")
        print(f"Reference: {case['reference']}")
        print(f"Base Model: {case['base_pred']}")
        print(f"Fine-tuned: {case['finetuned_pred']}")
        
        print("\nError Analysis:")
        base_words = set(case['base_pred'].split())
        ft_words = set(case['finetuned_pred'].split())
        ref_words = set(case['reference'].split())
        
        print(f"Words incorrectly removed: {base_words.intersection(ref_words) - ft_words.intersection(ref_words)}")
        print(f"Incorrect words added: {ft_words - base_words - ref_words}")

    # Advanced Visualization
    print("\nCreating advanced visualizations...")
    plt.figure(figsize=(20, 15))

    # 1. WER vs Utterance Length
    plt.subplot(2, 2, 1)
    plt.scatter([x['ref_length'] for x in base_patterns[1]], 
                [x['wer'] for x in base_patterns[1]], 
                alpha=0.5, label='Base Model', color='lightcoral')
    plt.scatter([x['ref_length'] for x in finetuned_patterns[1]], 
                [x['wer'] for x in finetuned_patterns[1]], 
                alpha=0.5, label='Fine-tuned', color='lightgreen')
    plt.xlabel('Utterance Length (words)')
    plt.ylabel('WER (%)')
    plt.title('WER vs Utterance Length')
    plt.legend()

    # 2. Performance by Category
    plt.subplot(2, 2, 2)
    categories = ['short', 'medium', 'long']
    base_wers = [base_patterns[0][cat]['avg_wer'] for cat in categories]
    ft_wers = [finetuned_patterns[0][cat]['avg_wer'] for cat in categories]
    x = np.arange(len(categories))
    width = 0.35

    plt.bar(x - width/2, base_wers, width, label='Base Model', color='lightcoral')
    plt.bar(x + width/2, ft_wers, width, label='Fine-tuned', color='lightgreen')
    plt.xticks(x, categories)
    plt.ylabel('Average WER (%)')
    plt.title('Performance by Utterance Category')
    plt.legend()

    # 3. Performance Distributions
    plt.subplot(2, 2, 3)
    base_wers = [x['wer'] for x in base_patterns[1]]
    ft_wers = [x['wer'] for x in finetuned_patterns[1]]

    sns.kdeplot(data=base_wers, label='Base Model', color='lightcoral')
    sns.kdeplot(data=ft_wers, label='Fine-tuned', color='lightgreen')
    plt.axvline(np.mean(base_wers), color='lightcoral', linestyle='--')
    plt.axvline(np.mean(ft_wers), color='lightgreen', linestyle='--')
    plt.xlabel('Word Error Rate (%)')
    plt.title('WER Distribution')
    plt.legend()

    # 4. Improvement Distribution
    plt.subplot(2, 2, 4)
    improvements = [b['wer'] - f['wer'] for b, f in zip(base_patterns[1], finetuned_patterns[1])]
    plt.hist(improvements, bins=30, color='skyblue', alpha=0.7)
    plt.axvline(np.mean(improvements), color='red', linestyle='--', 
                label=f'Mean: {np.mean(improvements):.2f}%')
    plt.xlabel('WER Improvement (%)')
    plt.ylabel('Count')
    plt.title('Distribution of Improvements\n(Positive = Better)')
    plt.legend()

    plt.tight_layout()
    plt.savefig('detailed_analysis.png')
    plt.close()

    # Print Results Overview
    print("\nOverall Results")
    print("=" * 50)

    print("\n1. Overall Performance:")
    print(f"Base Model WER: {results['base_model']['wer']:.2f}%")
    print(f"Fine-tuned WER: {results['finetuned']['wer']:.2f}%")
    print(f"WER Improvement: {results['base_model']['wer'] - results['finetuned']['wer']:.2f}%")

    print("\n2. Character Error Rate (CER) Analysis:")
    print(f"Base Model CER: {results['base_model']['cer']:.2f}%")
    print(f"Fine-tuned CER: {results['finetuned']['cer']:.2f}%")
    print(f"CER Improvement: {results['base_model']['cer'] - results['finetuned']['cer']:.2f}%")

    print("\n3. Analysis by Utterance Length:")
    for category in categories:
        base_stats = base_patterns[0][category]
        ft_stats = finetuned_patterns[0][category]
        
        print(f"\n{category.title()} utterances:")
        if base_stats['count'] > 0:
            print(f"Number of samples: {base_stats['count']}")
            print("Base Model:")
            print(f"  - Average WER: {base_stats['avg_wer']:.2f}% ± {base_stats['std_wer']:.2f}%")
            print(f"  - Median WER: {base_stats['median_wer']:.2f}%")
            print("Fine-tuned Model:")
            print(f"  - Average WER: {ft_stats['avg_wer']:.2f}% ± {ft_stats['std_wer']:.2f}%")
            print(f"  - Median WER: {ft_stats['median_wer']:.2f}%")
        else:
            print("No samples in this category")

    # Save all transcriptions
    transcription_results = {
        'samples': [{
            'reference': base_pattern['reference'],
            'base_prediction': base_pattern['prediction'],
            'finetuned_prediction': ft_pattern['prediction'],
            'base_wer': base_pattern['wer'],
            'finetuned_wer': ft_pattern['wer'],
            'wer_improvement': base_pattern['wer'] - ft_pattern['wer'],
            'utterance_length': base_pattern['ref_length']
        } for base_pattern, ft_pattern in zip(base_patterns[1], finetuned_patterns[1])]
    }

    # Save all results
    print("\nSaving all results...")
    
    # Save raw results for future analysis
    with open('evaluation_results.pkl', 'wb') as f:
        pickle.dump({
            'results': results,
            'base_patterns': base_patterns,
            'finetuned_patterns': finetuned_patterns,
            'improvement_analysis': improvement_analysis
        }, f)

    # Save comprehensive results (JSON for readability)
    comprehensive_results = {
        'metadata': {
            'evaluation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'base_model': eval_config.base_model_path,
            'finetuned_model': eval_config.finetuned_model_path,
            'num_samples': eval_config.num_samples,
            'dataset': f"{eval_config.dataset_name}/{eval_config.dataset_config}"
        },
        'overall_metrics': results,
        'improvement_analysis': {
            'mean_improvement': float(np.mean(improvements)),
            'median_improvement': float(np.median(improvements)),
            'std_improvement': float(np.std(improvements)),
            'percent_improved': float((np.array(improvements) > 0).mean()*100),
            'best_cases': improvement_analysis['best_improvements'][:3],
            'worst_cases': improvement_analysis['worst_cases'][:3]
        }
    }
    
    with open('comprehensive_results.json', 'w') as f:
        json.dump(comprehensive_results, f, indent=4)

    # Save transcriptions separately for easy access
    with open('transcriptions.json', 'w') as f:
        json.dump(transcription_results, f, indent=4)

    print("\nEvaluation complete. Results saved to:")
    print("- comprehensive_results.json (readable results)")
    print("- evaluation_results.pkl (complete data for further analysis)")
    print("- transcriptions.json (all transcriptions)")
    print("- dataset_distributions.png")
    print("- detailed_analysis.png")
    print("- asr_analysis.png")

except Exception as e:
    print(f"\nError during evaluation: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
