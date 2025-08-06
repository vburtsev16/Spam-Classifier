import torch
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from config import config
from pathlib import Path
import pandas as pd

from tokenizers.models import WordPiece
from tokenizers import Tokenizer
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace

def get_all_messages(ds):
    for item in ds['Message']:
        yield item

def get_tokenizer(config, ds):
    tokenizer_path = Path(config['tokenizer_path'])
    if not Path(tokenizer_path).exists():
        tokenizer = Tokenizer(WordPiece(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordPieceTrainer(special_tokens=['[UNK]', '[CLS]', '[SEP]', '[PAD]'])
        tokenizer.train_from_iterator(get_all_messages(ds), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

class ClsDataset(Dataset):
    def __init__(self, ds, tokenizer, seq_len):
        self.ds = ds
        self.tokenizer = tokenizer
        self.seq_len = seq_len

        self.cls_token = torch.tensor([tokenizer.token_to_id("[CLS]")], dtype=torch.int64)
        self.sep_token = torch.tensor([tokenizer.token_to_id("[SEP]")], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample_row = self.ds.iloc[idx]
        sample_text = str(sample_row['Message'])
        input_tokens = self.tokenizer.encode(sample_text).ids

        # Truncate if too long
        max_input_length = self.seq_len - 2  # for [CLS] and [SEP]
        if len(input_tokens) > max_input_length:
            input_tokens = input_tokens[:max_input_length]

        # Create sequence with special tokens
        sequence = [self.tokenizer.token_to_id("[CLS]")]
        sequence += input_tokens
        sequence += [self.tokenizer.token_to_id("[SEP]")]

        # Pad sequence to fixed length
        padding_length = self.seq_len - len(sequence)
        if padding_length > 0:
            sequence += [self.tokenizer.token_to_id("[PAD]")] * padding_length

        encoder_input = torch.tensor(sequence, dtype=torch.int64)

        target = self.ds['Category'].iloc[idx]
        return encoder_input, target

def get_ds(config):
    spam_dataset = pd.read_csv('data.csv')

    spam_dataset['Category'] = spam_dataset['Category'].replace({'ham': 1, 'spam': 0})
    spam_dataset['Message'] = spam_dataset['Message'].astype(str)
    spam_dataset['Category'] = spam_dataset['Category'].astype(int)

    messages = spam_dataset['Message'].tolist()
    targets = spam_dataset['Category'].tolist()

    tokenizer = get_tokenizer(config, messages)

    train_df, val_df = train_test_split(spam_dataset, test_size=0.1)

    train_ds = ClsDataset(train_df, tokenizer,
                                config['seq_len'])
    val_ds = ClsDataset(val_df, tokenizer,
                              config['seq_len'])
    max_len = 0

    for item in messages:
        messages_idx = tokenizer.encode(item).ids
        max_len = max(max_len, len(messages_idx))

    print(max_len)

    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)  # creating Dataloader
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=True)  # creating Dataloader

    return train_loader, val_loader, tokenizer

train_loader, val_loader, tokenizer = get_ds(config)