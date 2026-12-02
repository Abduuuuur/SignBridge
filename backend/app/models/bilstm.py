
import torch
import torch.nn as nn

from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_classes
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, X, lengths):

        packed_input = pack_padded_sequence(
            X,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed_input)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.classifier(combined)
