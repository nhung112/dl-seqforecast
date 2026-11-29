import torch
from torch import nn


class CNNBiLSTMSeq2Seq(nn.Module):
    def __init__(self, vocab_size=13, pad=0, attention=True, hidden_size=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, hidden_size, 3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
        )
        self.sequence_encoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=pad)
        self.init_hidden = nn.Linear(2 * hidden_size, hidden_size)
        self.init_cell = nn.Linear(2 * hidden_size, hidden_size)
        self.attention = attention
        if attention:
            self.key = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            self.query = nn.Linear(hidden_size, hidden_size, bias=False)
            self.score = nn.Linear(hidden_size, 1, bias=False)
        self.decoder = nn.LSTMCell(64 + 2 * hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def encode(self, images):
        # (B, C, H, W) -> (B, W, C), preserving horizontal positions.
        features = self.cnn(images).mean(dim=2).transpose(1, 2)
        features, _ = self.sequence_encoder(features)
        pooled = features.mean(dim=1)
        keys = self.key(features) if self.attention else None
        state = self.init_hidden(pooled).tanh(), self.init_cell(pooled).tanh()
        return features, pooled, keys, state

    def step(self, token, state, features, pooled, keys):
        context = pooled
        if self.attention:
            scores = self.score((keys + self.query(state[0])[:, None]).tanh())
            weights = scores.softmax(dim=1)
            context = (weights * features).sum(dim=1)
        decoder_input = torch.cat((self.embedding(token), context), dim=-1)
        state = self.decoder(decoder_input, state)
        return self.output(state[0]), state

    def forward(self, images, decoder_inputs):
        features, pooled, keys, state = self.encode(images)
        outputs = []
        for token in decoder_inputs.unbind(dim=1):
            logits, state = self.step(token, state, features, pooled, keys)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def generate(self, images, sos, eos, pad, max_steps):
        features, pooled, keys, state = self.encode(images)
        token = torch.full((images.size(0),), sos, device=images.device)
        finished = torch.zeros_like(token, dtype=torch.bool)
        outputs = []
        for _ in range(max_steps):
            logits, state = self.step(token, state, features, pooled, keys)
            logits[:, [pad, sos]] = -torch.inf
            token = logits.argmax(dim=-1).masked_fill(finished, eos)
            outputs.append(token)
            finished |= token.eq(eos)
        return torch.stack(outputs, dim=1)
