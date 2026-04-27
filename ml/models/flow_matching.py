import torch
import torch.nn as nn

class ConditionalFlowNetwork(nn.Module):
    def __init__(self, input_dim=80, hidden_dim=256, num_layers=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1 + input_dim, hidden_dim), # x_t + t + condition
            *[nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)) for _ in range(num_layers)],
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x, t, condition):
        """
        x: [batch, dim] - Current state
        t: [batch, 1] - Time step [0, 1]
        condition: [batch, dim] - Noisy speech features
        """
        # Support inputs of shape [B, D] or spectrograms [B, D, T]
        if x.dim() == 3:
            B, D, T = x.shape
            # Flatten frames into batch dimension
            x_flat = x.permute(0, 2, 1).reshape(B * T, D)
            cond_flat = condition.permute(0, 2, 1).reshape(B * T, D)

            # t may be [B,1] -> expand to [B*T,1]
            if t.dim() == 2 and t.shape[0] == B:
                t_flat = t.repeat_interleave(T, dim=0)
            else:
                t_flat = t.reshape(-1, 1)

            inputs = torch.cat([x_flat, t_flat, cond_flat], dim=-1)
            out_flat = self.net(inputs)
            out = out_flat.reshape(B, T, D).permute(0, 2, 1)
            return out

        inputs = torch.cat([x, t, condition], dim=-1)
        return self.net(inputs)

class FlowMatcher:
    def __init__(self, model, sigma=0.1):
        self.model = model
        self.sigma = sigma

    def loss(self, x0, x1, condition):
        """
        x0: Clean speech (target)
        x1: Gaussian noise (source)
        condition: Noisy speech
        """
        # Support both [B, D] and [B, D, T] shapes by flattening internally
        if x0.dim() == 3:
            B, D, T = x0.shape
            batch_size = B
            t = torch.rand(batch_size, 1, device=x0.device)

            xt = (1 - t.unsqueeze(-1)) * x0 + (t.unsqueeze(-1)) * x1
            ut = x1 - x0

            vt = self.model(xt, t, condition)
            return torch.mean((vt - ut) ** 2)

        batch_size = x0.shape[0]
        t = torch.rand(batch_size, 1, device=x0.device)

        # Linear probability path: xt = (1-t)x0 + t*x1
        xt = (1 - t) * x0 + t * x1

        # Target velocity: v_t = x1 - x0
        ut = x1 - x0

        # Predict velocity
        vt = self.model(xt, t, condition)

        return torch.mean((vt - ut) ** 2)


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return x + self.net(x)


class StudentConditionalFlowNetwork(nn.Module):
    """Smaller, more efficient student network.

    - Uses a small time embedding and residual MLP blocks
    - Keeps interface compatible with `ConditionalFlowNetwork`
    """
    def __init__(self, input_dim=80, hidden_dim=128, num_layers=3, dropout=0.0):
        super().__init__()

        # Simple time embedding: project scalar t to hidden_dim
        self.time_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Condition projection to hidden dim
        self.cond_proj = nn.Linear(input_dim, hidden_dim)

        # First layer consumes x, time embedding, and projected condition
        self.input_proj = nn.Linear(input_dim + hidden_dim + hidden_dim, hidden_dim)

        # Residual blocks (lightweight)
        self.res_blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)])

        # Final output projection back to input_dim (predict velocity)
        self.out_proj = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

        # Optional final normalization to stabilize student outputs
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x, t, condition):
        # x: [B, D], t: [B,1], condition: [B, D]
        t_emb = self.time_proj(t)
        c_emb = self.cond_proj(condition)

        h = torch.cat([x, t_emb, c_emb], dim=-1)
        h = self.input_proj(h)
        h = self.res_blocks(h)
        out = self.out_proj(h)
        return self.norm(out)
