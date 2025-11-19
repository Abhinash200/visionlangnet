import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderLSTM(nn.Module):
    def __init__(self, embed_dim=256, hidden_dim=512, vocab_size=6000, vlad_dim=65536):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, embed_dim)

        # Project NetVLAD 32768 → 256
        self.feature_projection = nn.Linear(vlad_dim, embed_dim)

        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)

        projected = self.feature_projection(features)
        projected = projected.unsqueeze(1)

        inputs = torch.cat((projected, embeddings), 1)

        h, _ = self.lstm(inputs)
        logits = self.fc(h)

        return logits

    def sample(self, features, max_len=20):
        outputs = []
        states = None

        x = self.feature_projection(features).unsqueeze(1)

        for _ in range(max_len):
            h, states = self.lstm(x, states)
            out = self.fc(h.squeeze(1))
            _, predicted = out.max(1)

            outputs.append(predicted.item())

            x = self.embed(predicted).unsqueeze(1)

        return outputs

    def beam_search(self, features, beam_width=3, max_len=20):
        device = features.device
        
        x = self.feature_projection(features).unsqueeze(1)
        
        # (tokens, x, states, score)
        sequences = [[[], x, None, 0.0]]

        for _ in range(max_len):
            all_candidates = []

            for tokens, x, states, score in sequences:

                # If END token -> freeze sequence
                if len(tokens) > 0 and tokens[-1] == 2:
                    all_candidates.append([tokens, x, states, score])
                    continue

                h, new_states = self.lstm(x, states)
                logits = self.fc(h.squeeze(1))

                log_probs = F.log_softmax(logits, dim=-1)
                topk_log_probs, topk_ids = log_probs.topk(beam_width)

                for i in range(beam_width):
                    token_id = topk_ids[i].item()
                    candidate_score = score + topk_log_probs[i].item()

                    candidate = [
                        tokens + [token_id],
                        self.embed(topk_ids[i]).unsqueeze(1),
                        new_states,
                        candidate_score
                    ]
                    all_candidates.append(candidate)

            ordered = sorted(all_candidates, key=lambda x: x[3], reverse=True)
            sequences = ordered[:beam_width]

        return sequences[0][0]
