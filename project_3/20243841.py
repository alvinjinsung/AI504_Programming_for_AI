import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2Tokenizer, GPT2Config, GPT2LMHeadModel,
    ViTModel, ViTConfig, VisionEncoderDecoderModel, VisionEncoderDecoderConfig, AutoImageProcessor,
    AdamW, get_linear_schedule_with_warmup
)
import numpy as np
from PIL import Image
import json
from datasets import load_dataset
import copy
import os
import argparse
import random
from tqdm import tqdm



# Constants
CIFAR_BATCH_SIZE = 64
LM_BATCH_SIZE = 16
VL_BATCH_SIZE = 8
MAX_LENGTH = 128
HIDDEN_SIZE = 768
NUM_EPOCHS_VISION = 2
NUM_EPOCHS_TEXT = 10
NUM_EPOCHS_VLM = 5
IMG_PATCH = '<img>'
NUM_IMG_TOKEN = 32
VLM_MAX_LENGTH = 32

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# CIFAR-10 Dataset and DataLoader
def get_cifar10_loaders():
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                          download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=CIFAR_BATCH_SIZE,
                           shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                         download=True, transform=transform)
    testloader = DataLoader(testset, batch_size=CIFAR_BATCH_SIZE,
                          shuffle=False, num_workers=2)
    
    return trainloader, testloader

# ELI5 Dataset
class ELI5Dataset(Dataset):
    def __init__(self,tokenizer, MAX_POSITION_EMBEDDINGS, data_type):
        super().__init__()
        
        self.tokenizer = tokenizer
        self.block_size = MAX_POSITION_EMBEDDINGS
        
        if data_type == "train":
            data = load_dataset("eli5_category", split="train[:3000]", trust_remote_code=True)
            data = data.select(range(1000))
        elif data_type == "valid":
            data = load_dataset("eli5_category", split="validation1[:2000]", trust_remote_code=True)
        elif data_type == "test":
            data = load_dataset("eli5_category", split="test[:20]", trust_remote_code=True)

        data = data.flatten() 
        data = data.map(self.preprocess_function, batched=True,num_proc=8,remove_columns=data.column_names)
        data = data.map(self.group_texts, batched=True, num_proc=8)
        result =[]
        for i in data:
            result.append(i['input_ids'])
        self.final_data = torch.tensor(result).to(torch.int64)
        
    def preprocess_function(self, examples):
        return self.tokenizer([" ".join(x) for x in examples["answers.text"]])
    
    def group_texts(self, examples):

        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]]) 
        if total_length >= (self.block_size-2):
            total_length = (total_length // (self.block_size-2)) * (self.block_size-2)
        result = {
            k: [[self.tokenizer.bos_token_id]+t[i : i + self.block_size-2]+[self.tokenizer.eos_token_id] for i in range(0, total_length, self.block_size-2)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result
        
    def __len__(self):
        return len(self.final_data)
    
    def __getitem__(self, idx):
        return self.final_data[idx]

# LLaVA Dataset
def transform_fn(is_train):
    if is_train:
        return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    else:
        return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

# Do not change
class LLaVADataset(Dataset):
    def __init__(self, json_file, img_path, tokenizer, is_train):
        super().__init__()

        self.transform = transform_fn(is_train)

        self.json_file = json_file

        self.tokenizer = tokenizer
        self.img_path = img_path

        self.ignore_idx = -100
        self.begin_signal = tokenizer.bos_token
        self.end_signal = tokenizer.eos_token

        with open(self.json_file) as json_file:
            data = json.load(json_file)

        if is_train:
            data = data[:1000]
        else:
            data = data[1000:]

        self.data = data

    def preprocess(self, conversation):
        question = self.begin_signal + "human: " + conversation[0]['value'] + self.end_signal
        answer = self.begin_signal + "assistant: " + conversation[1]['value'] + self.end_signal

        tokenized_q = self.tokenizer(question, return_tensors="pt")

        combined_qa = question + answer
        tokenized_qa = self.tokenizer(combined_qa, padding="max_length", truncation=True,
                                      max_length=VLM_MAX_LENGTH, return_tensors="pt")

        input_ids = tokenized_qa.input_ids[0]
        label = copy.deepcopy(input_ids)
        len_of_q = len(tokenized_q.input_ids[0])
        label[:len_of_q] = self.ignore_idx

        len_of_pad = tokenized_qa.input_ids.eq(self.tokenizer.pad_token_id).sum().item()
        label[-len_of_pad:] = self.ignore_idx

        return input_ids, label
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        meta = self.data[idx]

        image_id = meta['image']
        image = Image.open(os.path.join(self.img_path, image_id)).convert('RGB')
        image = self.transform(image)

        conversation = meta['conversation']
        input_id, label = self.preprocess(conversation)

        return dict(image=image, input_ids=input_id, label=label)


#################### changeable below #####################

def train_vision_encoder(trainloader, device):
    model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k").to(device)
    classifier = nn.Linear(model.config.hidden_size, 10).to(device)

    optimizer = AdamW(list(model.parameters()) + list(classifier.parameters()), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    transform_resize = transforms.Resize((224, 224))

    model.train()

    for epoch in range(NUM_EPOCHS_VISION):
        total_loss = 0
        progress_bar = tqdm(trainloader, desc=f"Epoch {epoch + 1}", unit="batch")

        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)
            images = transform_resize(images)  # Resize CIFAR-10 images to 224x224

            optimizer.zero_grad()
            outputs = model(pixel_values=images)
            cls_emb = outputs.last_hidden_state[:, 0, :]  # Extract CLS token
            logits = classifier(cls_emb)

            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            progress_bar.set_postfix(loss=loss.item())

        print(f"Vision Encoder Training - Avg Loss: {total_loss / len(trainloader):.4f}")

    return model

def train_text_decoder(tokenizer, dataloader, device):
    decoder_config = GPT2Config.from_pretrained("gpt2", add_cross_attention=True, is_decoder=True)
    model = GPT2LMHeadModel.from_pretrained("gpt2", config=decoder_config)
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)

    optimizer = AdamW(model.parameters(), lr=1e-4)
    model.train()

    for epoch in range(NUM_EPOCHS_TEXT):
        total_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}", unit="batch")

        for batch in progress_bar:
            batch = batch.to(device)
            optimizer.zero_grad()
            outputs = model(input_ids=batch, labels=batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            progress_bar.set_postfix(loss=loss.item())

        print(f"Text Decoder Training - Avg Loss: {total_loss / len(dataloader):.4f}")

    return model

def train_vision_language_model(tokenizer, vision_encoder, text_decoder, llava_train_loader, device):
    config = VisionEncoderDecoderConfig.from_encoder_decoder_configs(vision_encoder.config, text_decoder.config)
    model = VisionEncoderDecoderModel(config=config).to(device)

    model.encoder.load_state_dict(vision_encoder.state_dict(), strict=True)
    model.decoder.load_state_dict(text_decoder.state_dict(), strict=True)
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    optimizer = AdamW(model.parameters(), lr=1e-4)
    total_steps = len(llava_train_loader) * NUM_EPOCHS_VLM
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=30, num_training_steps=total_steps)

    model.train()

    for epoch in range(NUM_EPOCHS_VLM):
        total_loss = 0
        progress_bar = tqdm(llava_train_loader, desc=f"Epoch {epoch + 1}", unit="batch")

        for batch in progress_bar:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            labels = batch['label'].to(device)
            images = F.interpolate(images, size=(224, 224))  # Resize images

            optimizer.zero_grad()
            outputs = model(pixel_values=images, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

            progress_bar.set_postfix(loss=loss.item())

        print(f"Vision-Language Model Training - Avg Loss: {total_loss / len(llava_train_loader):.4f}")

    return model

def evaluate_and_save_logits(model, test_llava_loader, device):

    print("Evaluating Vision-Language Model on test set...")
    # Set model to evaluation mode
    model.eval()
    all_logits = []

    # Disable gradient computation for evaluation
    with torch.no_grad():
        for batch in tqdm(test_llava_loader, desc="Generating logits", unit="batch"):
            # Move inputs to the correct device
            images = batch['image'].to(device)  # Image tensor
            input_ids = batch['input_ids'].to(device)  # Input tokens

            # Resize images to 224x224 for ViT compatibility
            images = F.interpolate(images, size=(224, 224))

            # Forward pass to compute logits
            outputs = model(pixel_values=images, decoder_input_ids=input_ids)
            logits = outputs.logits

            # Truncate logits to GPT-2 vocab size (50257)
            logits = logits[:, :, :50257]

            # Convert logits to numpy and append
            all_logits.append(logits.cpu().numpy())

    # Stack logits into a single NumPy array
    logits_array = np.concatenate(all_logits, axis=0)  # Shape: (20, 32, 50257)

    # Save logits as a NumPy file
    output_file = "20243841.npy"
    np.save(output_file, logits_array)
    print(f"Saved logits to {output_file} with shape {logits_array.shape}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json_path', type=str)
    parser.add_argument('--image_folder_path', type=str)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens(IMG_PATCH, special_tokens=True)

    cifar_trainloader, cifar_testloader = get_cifar10_loaders()

    eli5_dataset = ELI5Dataset(tokenizer, MAX_LENGTH, 'train')
    eli5_loader = DataLoader(eli5_dataset, batch_size=LM_BATCH_SIZE, shuffle=True)

    llava_dataset = LLaVADataset(args.json_path, args.image_folder_path, tokenizer, is_train=True)
    llava_loader = DataLoader(llava_dataset, batch_size=VL_BATCH_SIZE, shuffle=True)

    test_llava_dataset = LLaVADataset(args.json_path, args.image_folder_path, tokenizer, is_train=False)
    test_llava_loader = DataLoader(test_llava_dataset, batch_size=VL_BATCH_SIZE, shuffle=False)

    # Step 1: Train Vision Encoder on CIFAR-10
    print("Training vision encoder on CIFAR-10...")
    vit_model = train_vision_encoder(cifar_trainloader, device)

    # Step 2: Train Text Decoder on ELI5
    print("Training text decoder on ELI5...")
    decoder = train_text_decoder(tokenizer, eli5_loader, device)

    # Step 3: Combine and Train Vision-Language Model
    print("Training vision-language model...")
    vlm_model = train_vision_language_model(tokenizer, vit_model, decoder, llava_loader, device)

    # Step 4: Evaluate and Save Logits
    print("Evaluating and saving logits...")
    evaluate_and_save_logits(vlm_model, test_llava_loader, device)
    print("Finished successfully!")


if __name__ == "__main__":
    main()