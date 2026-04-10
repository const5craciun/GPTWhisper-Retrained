from datasets import load_dataset, Audio
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import torch
import evaluate

print("Loading metric")
# Load WER evaluation metric
wer_metric = evaluate.load("wer")
print("Done loading metric")

def prepare_sample(batch, processor):
    """
    Prepares an audio sample by extracting input features and the reference text.
    """
    print("Preparing audio sample...")
    input_features = processor.feature_extractor(
        batch["audio"]["array"], sampling_rate=16000, return_tensors="pt"
    ).input_features

    reference_text = batch["sentence"]

    print(f"Sample prepared with reference text: {reference_text}")
    return input_features, reference_text


def evaluate_model(model, processor, dataset):
    """
    Evaluates the Whisper model on the test dataset and calculates Word Error Rate (WER).
    """
    predictions = []
    references = []

    print("Starting evaluation...")
    for batch_idx, batch in enumerate(dataset):
        print(f"Processing batch {batch_idx + 1}/{len(dataset)}...")
        
        # Prepare audio sample
        input_features, reference_text = prepare_sample(batch, processor)

        # Generate prediction with attention mask
        attention_mask = torch.ones(input_features.shape[-2:], dtype=torch.long).to(model.device)
        with torch.no_grad():
            print("Generating prediction...")
            predicted_ids = model.generate(input_features, attention_mask=attention_mask)

        # Decode predicted and reference text
        predicted_text = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        # Append to lists
        predictions.append(predicted_text)
        references.append(reference_text)

        print(f"Predicted: {predicted_text}")
        print(f"Reference: {reference_text}")
        print("-" * 50)

    # Calculate WER
    print("Calculating Word Error Rate (WER)...")
    wer = wer_metric.compute(predictions=predictions, references=references)
    return wer


# Load pretrained model and processor
print("Loading model and processor...")
model_base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
processor_base = WhisperProcessor.from_pretrained("openai/whisper-small", language="en", task="transcribe")


model_tune = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
processor_tune = WhisperProcessor.from_pretrained("openai/cbc/whisper-small-ftspeech", language="en", task="transcribe")

# Load and preprocess test dataset
print("Loading and preprocessing test dataset...")
test_dataset = load_dataset("mozilla-foundation/common_voice_15_0", "en")

test_dataset = test_dataset.shuffle(seed=42).select(range(1000))
test_dataset = test_dataset.cast_column("audio", Audio(sampling_rate=16000))

# Evaluate the model
print("Evaluating the pre-trained model on the test dataset...")
wer_score_base = evaluate_model(model_base, processor_base, test_dataset)
wer_score_tune = evaluate_model(model_tune, processor_tune, test_dataset)

# Print the final WER score
print(f"Word Error Rate (WER) for base model: {wer_score_base:.2f}")
print(f"Word Error Rate (WER) for fine-tuned model: {wer_score_tune:.2f}")

