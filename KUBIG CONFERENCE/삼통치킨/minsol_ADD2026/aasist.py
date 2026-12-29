"""AASIST (Jung et al., ICASSP 2022) — re-implemented after clovaai/aasist (MIT).

Random initialisation only. No pretrained checkpoint is ever loaded here
(ADD 2026 rule 3). The sinc front-end filters are fixed mel-spaced band-pass
filters computed analytically, as in the original code.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = _xavier(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x):
        x = self.input_drop(x)
        att = _pairwise(x)
        att = torch.tanh(self.att_proj(att))
        att = torch.matmul(att, self.att_weight) / self.temp
        att = F.softmax(att, dim=-2)
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        x = _bn(self.bn, x)
        return self.act(x)


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = _xavier(out_dim, 1)
        self.att_weight22 = _xavier(out_dim, 1)
        self.att_weight12 = _xavier(out_dim, 1)
        self.att_weightM = _xavier(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x1, x2, master=None):
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
        x = self.input_drop(x)
        att = self._att_map(x, n1, n2)
        # master node update
        att_m = torch.tanh(self.att_projM(x * master))
        att_m = F.softmax(torch.matmul(att_m, self.att_weightM) / self.temp, dim=-2)
        master = (self.proj_with_attM(torch.matmul(att_m.squeeze(-1).unsqueeze(1), x))
                  + self.proj_without_attM(master))
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        x = self.act(_bn(self.bn, x))
        return x.narrow(1, 0, n1), x.narrow(1, n1, n2), master

    def _att_map(self, x, n1, n2):
        att = torch.tanh(self.att_proj(_pairwise(x)))
        board = torch.zeros_like(att[:, :, :, 0]).unsqueeze(-1)
        board[:, :n1, :n1] = torch.matmul(att[:, :n1, :n1], self.att_weight11)
        board[:, n1:, n1:] = torch.matmul(att[:, n1:, n1:], self.att_weight22)
        board[:, :n1, n1:] = torch.matmul(att[:, :n1, n1:], self.att_weight12)
        board[:, n1:, :n1] = torch.matmul(att[:, n1:, :n1], self.att_weight12)
        return F.softmax(board / self.temp, dim=-2)


class GraphPool(nn.Module):
    def __init__(self, k, in_dim, p):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h):
        scores = torch.sigmoid(self.proj(self.drop(h)))
        n = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n, dim=1)
        return torch.gather(h * scores, 1, idx.expand(-1, -1, h.size(2)))


class SincConv(nn.Module):
    """Fixed mel-spaced sinc band-pass filters (non-learnable, as in AASIST)."""

    def __init__(self, out_channels, kernel_size, sample_rate=16000):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels, self.kernel_size = out_channels, kernel_size
        to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
        to_hz = lambda mel: 700 * (10 ** (mel / 2595) - 1)
        f = int(sample_rate / 2) * np.linspace(0, 1, 257)
        fmel = to_mel(f)
        bands = to_hz(np.linspace(fmel.min(), fmel.max(), out_channels + 1))
        hsupp = np.arange(-(kernel_size - 1) / 2, (kernel_size - 1) / 2 + 1)
        bp = np.zeros((out_channels, kernel_size))
        for i in range(out_channels):
            fmin, fmax = bands[i], bands[i + 1]
            h_high = (2 * fmax / sample_rate) * np.sinc(2 * fmax * hsupp / sample_rate)
            h_low = (2 * fmin / sample_rate) * np.sinc(2 * fmin * hsupp / sample_rate)
            bp[i] = np.hamming(kernel_size) * (h_high - h_low)
        self.register_buffer('filters', torch.tensor(bp, dtype=torch.float32).view(out_channels, 1, kernel_size))

    def forward(self, x):
        return F.conv1d(x, self.filters)


class ResidualBlock(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(2, 3), padding=(1, 1))
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], kernel_size=(2, 3), padding=(0, 1))
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(1, 3), padding=(0, 1))
        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        identity = x
        # NB: the reference implementation computes bn1/selu but then feeds `x`
        # (not the normalised tensor) to conv1. Kept for faithfulness.
        if not self.first:
            _ = self.selu(self.bn1(x))
        out = self.conv1(x)
        out = self.conv2(self.selu(self.bn2(out)))
        if self.downsample:
            identity = self.conv_downsample(identity)
        return self.mp(out + identity)


class AASIST(nn.Module):
    def __init__(self, first_conv=128, filts=(70, [1, 32], [32, 32], [32, 64], [64, 64]),
                 gat_dims=(64, 32), pool_ratios=(0.5, 0.7, 0.5, 0.5),
                 temperatures=(2.0, 2.0, 100.0, 100.0), head='linear', oc_alpha=20.0, **_):
        super().__init__()
        # head='ocsoftmax' (D010, Zhang et al. 2021): cosine score s = <emb/|emb|, w/|w|> and
        # logits = [-s, s] * alpha / 2, so logit_real - logit_fake = alpha * s and every downstream
        # script (score = l1 - l0, threshold) works unchanged. Loss lives in train.py.
        self.head, self.oc_alpha = head, float(oc_alpha)
        self.conv_time = SincConv(filts[0], first_conv)
        self.first_bn = nn.BatchNorm2d(1)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)
        self.encoder = nn.Sequential(
            ResidualBlock(filts[1], first=True), ResidualBlock(filts[2]), ResidualBlock(filts[3]),
            ResidualBlock(filts[4]), ResidualBlock(filts[4]), ResidualBlock(filts[4]))
        n_spec = filts[0] // 3   # 70 sinc channels -> 23 after (3,3) max-pool
        self.pos_S = nn.Parameter(torch.randn(1, n_spec, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperatures[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperatures[2])
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        if head == 'ocsoftmax':
            self.oc_w = nn.Parameter(torch.randn(1, 5 * gat_dims[1]))
        else:
            self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x):
        """x: (B, T) float waveform. Returns (embedding, logits[fake, real])."""
        x = self.conv_time(x.unsqueeze(1)).unsqueeze(1)
        x = self.selu(self.first_bn(F.max_pool2d(torch.abs(x), (3, 3))))
        e = self.encoder(x)
        e_S = torch.max(torch.abs(e), dim=3)[0].transpose(1, 2) + self.pos_S
        out_S = self.pool_S(self.GAT_layer_S(e_S))
        e_T = torch.max(torch.abs(e), dim=2)[0].transpose(1, 2)
        out_T = self.pool_T(self.GAT_layer_T(e_T))

        out_T1, out_S1, m1 = self.HtrgGAT_layer_ST11(out_T, out_S, master=self.master1)
        out_S1, out_T1 = self.pool_hS1(out_S1), self.pool_hT1(out_T1)
        t_aug, s_aug, m_aug = self.HtrgGAT_layer_ST12(out_T1, out_S1, master=m1)
        out_T1, out_S1, m1 = out_T1 + t_aug, out_S1 + s_aug, m1 + m_aug

        out_T2, out_S2, m2 = self.HtrgGAT_layer_ST21(out_T, out_S, master=self.master2)
        out_S2, out_T2 = self.pool_hS2(out_S2), self.pool_hT2(out_T2)
        t_aug, s_aug, m_aug = self.HtrgGAT_layer_ST22(out_T2, out_S2, master=m2)
        out_T2, out_S2, m2 = out_T2 + t_aug, out_S2 + s_aug, m2 + m_aug

        out_T1, out_T2 = self.drop_way(out_T1), self.drop_way(out_T2)
        out_S1, out_S2 = self.drop_way(out_S1), self.drop_way(out_S2)
        m1, m2 = self.drop_way(m1), self.drop_way(m2)
        out_T, out_S, master = torch.max(out_T1, out_T2), torch.max(out_S1, out_S2), torch.max(m1, m2)
        if master.size(0) != out_T.size(0):
            master = master.expand(out_T.size(0), -1, -1)
        hidden = torch.cat([torch.max(torch.abs(out_T), dim=1)[0], out_T.mean(1),
                            torch.max(torch.abs(out_S), dim=1)[0], out_S.mean(1), master.squeeze(1)], dim=1)
        if self.head == 'ocsoftmax':
            s = F.normalize(self.drop(hidden), dim=1) @ F.normalize(self.oc_w, dim=1).t()   # (B, 1)
            return hidden, torch.cat([-s, s], dim=1) * (self.oc_alpha / 2)
        return hidden, self.out_layer(self.drop(hidden))


def _xavier(*size):
    p = nn.Parameter(torch.empty(*size))
    nn.init.xavier_normal_(p)
    return p


def _pairwise(x):
    n = x.size(1)
    x = x.unsqueeze(2).expand(-1, -1, n, -1)
    return x * x.transpose(1, 2)


def _bn(bn, x):
    s = x.size()
    return bn(x.reshape(-1, s[-1])).view(s)
