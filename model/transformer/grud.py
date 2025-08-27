import torch
import torch.nn as nn
import torch.nn.functional as F

class GRUD(nn.Module):
    """Stacked GRU-D with optional binary‑classification head.

    Parameters
    ----------
    input_size : int
        Number of dynamic features *C*.
    hidden_size : int
        Hidden dimension *H* (shared across layers).
    num_layers : int, default = 1
        Depth *L* of stacked recurrent layers.
    dropout : float, default = 0.0
        Dropout probability between layers / time steps (ignored if `num_layers == 1`).
    with_classifier : bool, default = True
        If *True*, appends a linear layer that maps the **final** hidden state of the
        top layer (shape *(B,H)*) to a single logit *(B,1)*.  Suitable for binary
        classification with `nn.BCEWithLogitsLoss`.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        *,
        with_classifier: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be ≥ 1")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_p = dropout
        self.with_classifier = with_classifier
        
        # ─── Input‑decay parameters (layer‑0 only) ──────────────────────────
        self.gamma_x = nn.Parameter(torch.ones(input_size))     # (C,)
        self.register_buffer("x_mean", torch.zeros(input_size))

        # ─── Hidden‑state decay parameters for each layer ──────────────────
        self.gamma_h = nn.Parameter(torch.ones(num_layers, hidden_size))  # (L,H)

        # ─── GRU / GRU‑D cells ─────────────────────────────────────────────
        cells = [nn.GRUCell(input_size, hidden_size)]  # layer‑0
        for _ in range(1, num_layers):
            cells.append(nn.GRUCell(hidden_size, hidden_size))  # layers 1…L‑1
        self.gru_cells = nn.ModuleList(cells)

        self._dropout = nn.Dropout(dropout) if dropout > 0 and num_layers > 1 else nn.Identity()

        # ─── Classification head (optional) ────────────────────────────────
        if with_classifier:
            self.classifier = nn.Linear(hidden_size, 1)

        self.reset_parameters()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def reset_parameters(self):
        nn.init.uniform_(self.gamma_x, 0.0, 1.0)
        nn.init.uniform_(self.gamma_h, 0.0, 1.0)

    @torch.no_grad()
    def set_x_mean(self, x_mean: torch.Tensor):
        if x_mean.shape != (self.input_size,):
            raise ValueError("x_mean must have shape (input_size,)")
        self.x_mean.copy_(x_mean)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        X: torch.Tensor,     # (B,C,T)
        M: torch.Tensor,     # (B,C,T)
        Delta: torch.Tensor, # (B,C,T)
        h0: torch.Tensor | None = None,  # (L,B,H) or None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run sequence through GRU‑D.

        Returns
        -------
        outputs : Tensor
            Hidden states from **top** layer over all time steps, shape *(B,H,T)*.
        h_n : Tensor
            Final hidden states for every layer, shape *(L,B,H)*.
        logits : Tensor | None
            Binary‑classification logits *(B,1)* if `with_classifier` is *True*; otherwise *None*.
        """
        B, C, T = X.shape
        L = self.num_layers

        # ----- initial hidden states -----
        if h0 is None:
            h_prev = [X.new_zeros(B, self.hidden_size) for _ in range(L)]
        else:
            if h0.shape != (L, B, self.hidden_size):
                raise ValueError("h0 must have shape (num_layers,B,hidden_size)")
            h_prev = [h0[layer] for layer in range(L)]

        # ----- buffers -----
        x_last = self.x_mean.unsqueeze(0).expand(B, -1)  # (B,C)

        base_gamma_x = torch.exp(-F.relu(self.gamma_x))        # (C,)
        base_gamma_h = torch.exp(-F.relu(self.gamma_h))        # (L,H)

        top_out = []

        # ===== Temporal loop =====
        for t in range(T):
            m_t = M[:, :, t]          # (B,C)
            d_t = Delta[:, :, t]      # (B,C)
            x_t = X[:, :, t]          # (B,C)

            # --- GRU‑D imputations on layer‑0 inputs ---
            g_xt = base_gamma_x.unsqueeze(0).expand_as(d_t).pow(d_t)
            x_hat = m_t * x_t + (1 - m_t) * (g_xt * x_last + (1 - g_xt) * self.x_mean)
            x_last = m_t * x_t + (1 - m_t) * x_last  # update last‑obs

            d_h = d_t.mean(dim=1)  # (B,)

            # --- stacked RNN ---
            layer_in = x_hat
            for layer_idx, cell in enumerate(self.gru_cells):
                g_ht = base_gamma_h[layer_idx].unsqueeze(0).pow(d_h.unsqueeze(1))
                h_prev[layer_idx] = g_ht * h_prev[layer_idx]  # decay

                h_cur = cell(layer_in, h_prev[layer_idx])
                h_prev[layer_idx] = h_cur  # prepare for next t

                layer_in = self._dropout(h_cur) if layer_idx < L - 1 else h_cur

            top_out.append(h_cur.unsqueeze(2))  # from last layer

        outputs = torch.cat(top_out, dim=2)   # (B,H,T)
        h_n = torch.stack(h_prev, dim=0)      # (L,B,H)

        logits = self.classifier(h_n[-1]) if self.with_classifier else None  # (B,1) or None
        return logits

# ---------------------------------------------------------------------------
# Quick sanity check ---------------------------------------------------------
# ---------------------------------------------------------------------------
# if __name__ == "__main__":
#     B, C, T = 3, 5, 15
#     H, L = 8, 2
#     X = torch.randn(B, C, T)
#     M = torch.randint(0, 2, (B, C, T)).float()
#     Delta = torch.rand(B, C, T) * 2

#     model = GRUD(C, H, num_layers=L, dropout=0.2, with_classifier=True)
#     model.set_x_mean(X.mean(dim=(0, 2)))

#     out, h_n, logits = model(X, M, Delta)
#     print("out", out.shape)     # (B,H,T)
#     print("h_n", h_n.shape)     # (L,B,H)
#     print("logits", logits.shape)  # (B,1)
