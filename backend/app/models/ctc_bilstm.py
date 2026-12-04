
import torch
import torch.nn as nn


class CTCBiLSTM(nn.Module):

    def __init__(
        self,
        input_size=276,
        hidden_size=64,
        num_classes=6
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x, lengths=None):

        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )

            packed_output, _ = self.lstm(packed)

            output, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=x.size(1)
            )

        else:
            output, _ = self.lstm(x)

        output = self.dropout(output)

        logits = self.classifier(output)

        # CTC expects: (time, batch, classes)
        return logits.log_softmax(dim=2).transpose(0, 1)
