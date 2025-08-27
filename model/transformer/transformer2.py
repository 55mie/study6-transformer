import torch
import torch.nn as nn

from model.try_clinicalbert.bert_encoder import ClinicalBERTEncoder

class Transformer(nn.Module):
    def __init__(self, time_size, gender_size, race_size, max_length, use_history, d_model, n_head, n_layers, dropout):
        super(Transformer, self).__init__()
        self.gender_embedding = nn.Embedding(gender_size, 4)
        self.race_embedding = nn.Embedding(race_size, 8)
        # self.info_proj = nn.Linear(1, max_length)
        if use_history:
            encoder = ClinicalBERTEncoder(model_path='/media/sda3/xsh-workspace/sepsis/compare_method/ours/model/try_clinicalbert/Bio_ClinicalBERT')
        # self.input_proj = nn.Linear(time_size+14, d_model)
        self.input_proj = nn.Linear(time_size, d_model)


        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=n_head,
                                                   dropout=dropout,
                                                   batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.act_out = nn.LogSoftmax(-1)
        self.fc_out = nn.Linear(d_model, 2)

    def forward(self, x, gender, race, age_weight, mask=None):
        """
        x: [batch_size, seq_len, input_dim]
        src_key_padding_mask: [batch_size, seq_len] with True for padded positions
        """
        
        if mask is not None:
            # x = x * mask
            mask_bool = mask.to(torch.bool)
            mask = mask_bool.any(dim=-1)

        # gender_emb = self.gender_embedding(gender.long()).unsqueeze(1).repeat(1, x.shape[1], 1)
        # race_emb = self.race_embedding(race.long()).unsqueeze(1).repeat(1, x.shape[1], 1)
        # age_weight = age_weight.unsqueeze(1).repeat(1, x.shape[1], 1)
        # # # info = self.info_proj(torch.cat([gender_emb, race_emb, age_weight], dim=-1).unsqueeze(-1)).permute(0, 2, 1)
        # x = torch.cat([x, age_weight, gender_emb, race_emb], dim=-1)
        
        x = self.input_proj(x)  # -> [batch_size, seq_len, model_dim]
        encoded = self.transformer_encoder(x, src_key_padding_mask=~mask)  # same shape

       
        out = encoded[:, 0, :]  # [batch_size, model_dim]
        preds = self.act_out(self.fc_out(out).squeeze(-1))  # [batch_size, num_classes]
        return preds