from typing import Any, Dict, List, Union
import torch
from dataclasses import dataclass

# Import the relevant libraries for logging in
from huggingface_hub import HfFolder
from datasets import load_dataset, DatasetDict, Audio
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor, WhisperForConditionalGeneration
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, EarlyStoppingCallback
import evaluate
from huggingface_hub import login

# Functions and procedures

def login_hugging_face(token: str) -> None:
    """
    Log in to Hugging Face portal with a given token.
    """
    # Log in directly by passing the token
    login(token)

    # Save the token in the local Hugging Face cache
    folder = HfFolder()
    folder.save_token(token)

    return None


def prepare_dataset(batch):
    """
    Prepare audio data to be suitable for Whisper AI model in batched mode.
    """
    # Process audio data in batches
    batch["input_features"] = [
        feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
        for audio in batch["audio"]
    ]
    
    # Process text data in batches
    batch["labels"] = [
        tokenizer(sentence).input_ids for sentence in batch["sentence"]
    ]
    
    return batch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Use Data Collator to perform Speech Seq2Seq with padding
    """
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


def compute_metrics(pred):
    """
    Define evaluation metrics. We will use the Word Error Rate (WER) metric.
    """
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * metric.compute(predictions=pred_str, references=label_str)

    return {"wer": wer}


#  Login to Hugging Face
token = # HG token
login_hugging_face(token)
print('We are logged in to Hugging Face now!')


#  Download the ftspeech dataset
ftspeech = DatasetDict()

# Load the ftspeech dataset
ftspeech["train"] = load_dataset("alexandrainst/ftspeech", split="train")
ftspeech["test"] = load_dataset("alexandrainst/ftspeech", split="test_balanced")


# Select a 10% Subset for Training (Optional)
# Uncomment if you want to reduce the dataset size for quicker experimentation
# ftspeech["train"] = ftspeech["train"].shuffle(seed=42).select([i for i in range(int(0.001 * len(ftspeech["train"])))] )
# ftspeech["test"] = ftspeech["test"].shuffle(seed=42).select([i for i in range(int(0.001 * len(ftspeech["test"])))] )

# Print dataset size to confirm
print(f"Training size: {len(ftspeech['train'])}")
print(f"Test size: {len(ftspeech['test'])}")


# Load WhisperFeatureExtractor and WhisperTokenizer
feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-medium", language="Danish", task="transcribe")

# Load WhisperProcessor
processor = WhisperProcessor.from_pretrained("openai/whisper-medium", language="Danish", task="transcribe")


#  Resample Audio (if necessary)
ftspeech = ftspeech.cast_column("audio", Audio(sampling_rate=16000))

print(f'{ftspeech["train"][0]}')


# Prepare the dataset for training
ftspeech = ftspeech.map(
    prepare_dataset,
    remove_columns=ftspeech.column_names["train"],
    batched=True,
    batch_size=8,
    num_proc=1  # Use multiprocessing to speed up the data processing
)


# Training and Evaluation

# Initialize DataCollator
data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# Define evaluation metric
metric = evaluate.load("wer")


#  Load a Pretrained Model
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium")

# Override generation arguments
model.config.forced_decoder_ids = None
model.config.suppress_tokens = []


# Define Training Configuration
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-medium-ftspeech",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,  # Increase by 2x for every 2x decrease in batch size
    learning_rate=1e-5,
    warmup_steps=200,
    max_steps=5000,  # Increased number of steps (previously 1000, increased to 5000)
    gradient_checkpointing=True,
    fp16=True,
    evaluation_strategy="steps",
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    generation_max_length=100,
    save_steps=500,  # Save the model every 500 steps (increased from 200)
    eval_steps=500,  # Evaluate every 500 steps (increased from 200)
    logging_steps=50,  # Log every 50 steps (increased from 25)
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",  # Use WER as the metric to track for best model
    greater_is_better=False,  # Lower WER is better
    push_to_hub=True  # Set to True for pushing the model to the Hub
)

# Initialize Trainer with EarlyStoppingCallback
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=ftspeech["train"],
    eval_dataset=ftspeech["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.01)]  # Add EarlyStoppingCallback here
)

# Save the processor object before starting training
processor.save_pretrained(training_args.output_dir)

# Training
print('Training is started.')
trainer.train()  # <-- Training begins here
print('Training is finished.')


kwargs = {
    "dataset_tags": "alexandrainst/ftspeech",
    "dataset": "ftspeech",  
    "dataset_args": "split: test",  
    "language": "dk",  
    "model_name": "Whisper medium FTSpeech - cbc", 
    "finetuned_from": "openai/whisper-medium",
    "tasks": "automatic-speech-recognition",
    "tags": "hf-asr-leaderboard",
}

trainer.push_to_hub(**kwargs)
print('Trained model uploaded to the Hugging Face Hub')

