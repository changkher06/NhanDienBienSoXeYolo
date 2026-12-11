"""Mô hình OCR: CRNN + CTC (baseline) và PlateFormer-2D (đề xuất).

PlateFormer-2D: CNN encoder giữ bản đồ 2D -> mã vị trí 2D -> Transformer encoder
-> Transformer decoder tự hồi quy với cross-attention 2D. Decoder tự học thứ tự
đọc nên đọc được biển 2 dòng mà không cần tách dòng.

Biến thể cho ablation:
  pos2d=False          : bỏ mã vị trí 2D (A3)
  collapse_height=True : gộp chiều cao, chỉ attention theo chiều ngang (A2)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


def make_backbone(channels=(64, 128, 256, 256), strides=((2, 2), (2, 2), (2, 2), (1, 1))):
    layers = [nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)]
    cin = 32
    for cout, s in zip(channels, strides):
        layers += [BasicBlock(cin, cout, s), BasicBlock(cout, cout, 1)]
        cin = cout
    return nn.Sequential(*layers), cin


# ---------------------------------------------------------------- CRNN + CTC
class CRNN(nn.Module):
    """CNN -> gộp chiều cao -> BiLSTM -> CTC. Stride ngang 4 để đủ bước thời gian."""

    def __init__(self, num_classes, hidden=256):
        super().__init__()
        self.backbone, c = make_backbone(strides=((2, 2), (2, 2), (2, 1), (2, 1)))
        self.rnn = nn.LSTM(c, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        f = self.backbone(x)              # B,C,h,w
        f = f.mean(dim=2).transpose(1, 2) # B,w,C
        y, _ = self.rnn(f)
        return self.head(y)               # B,T,K (logits)


# ---------------------------------------------------------------- PlateFormer-2D
def sine_pos_2d(d_model, h, w, device):
    """Mã vị trí sinusoidal: nửa kênh cho trục y, nửa cho trục x."""
    half = d_model // 2
    div = torch.exp(torch.arange(0, half, 2, device=device).float() * (-math.log(10000.0) / half))
    ys = torch.arange(h, device=device).float()[:, None] * div
    xs = torch.arange(w, device=device).float()[:, None] * div
    pe_y = torch.cat([ys.sin(), ys.cos()], 1)[:, None, :].expand(h, w, half)
    pe_x = torch.cat([xs.sin(), xs.cos()], 1)[None, :, :].expand(h, w, half)
    return torch.cat([pe_y, pe_x], -1).reshape(h * w, d_model)


def sine_pos_1d(d_model, n, device):
    pos = torch.arange(n, device=device).float()[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(n, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class DecoderLayer(nn.Module):
    """Pre-norm decoder layer; trả về trọng số cross-attention khi cần vẽ."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, causal, pad_mask=None, need_weights=False):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h, h, attn_mask=causal, key_padding_mask=pad_mask,
                                         need_weights=False)[0])
        h = self.n2(x)
        y, w = self.cross(h, memory, memory, need_weights=need_weights, average_attn_weights=True)
        x = x + self.drop(y)
        x = x + self.drop(self.ff(self.n3(x)))
        return x, w

    def cross_kv(self, memory):
        """K, V của cross-attention: chỉ phụ thuộc ảnh nên tính 1 lần cho cả chuỗi."""
        d = memory.size(-1)
        w, b = self.cross.in_proj_weight, self.cross.in_proj_bias
        k = F.linear(memory, w[d:2 * d], b[d:2 * d])
        v = F.linear(memory, w[2 * d:], b[2 * d:])
        return _heads(k, self.cross.num_heads), _heads(v, self.cross.num_heads)

    def step(self, x, cache, ckv):
        """Giải mã 1 token (x: B,1,D) với cache K/V của self-attention. Dùng khi suy luận (eval)."""
        d, h = x.size(-1), self.self_attn.num_heads
        qkv = F.linear(self.n1(x), self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = (_heads(t, h) for t in qkv.chunk(3, -1))
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.size(0), 1, d)
        x = x + self.self_attn.out_proj(a)
        wq, bq = self.cross.in_proj_weight[:d], self.cross.in_proj_bias[:d]
        q = _heads(F.linear(self.n2(x), wq, bq), h)
        a = F.scaled_dot_product_attention(q, ckv[0], ckv[1]).transpose(1, 2).reshape(x.size(0), 1, d)
        x = x + self.cross.out_proj(a)
        x = x + self.ff(self.n3(x))
        return x, (k, v)


def _heads(x, h):
    B, L, D = x.shape
    return x.view(B, L, h, D // h).transpose(1, 2)


class PlateFormer(nn.Module):
    def __init__(self, num_classes, max_len=10, d_model=256, heads=8, enc_layers=2, dec_layers=3,
                 ff=1024, dropout=0.1, pos2d=True, collapse_height=False):
        super().__init__()
        self.max_len, self.d, self.pos2d, self.collapse = max_len, d_model, pos2d, collapse_height
        self.backbone, c = make_backbone()
        self.proj = nn.Conv2d(c, d_model, 1)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu",
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False) if enc_layers else None
        self.embed = nn.Embedding(num_classes, d_model)
        self.layers = nn.ModuleList(DecoderLayer(d_model, heads, ff, dropout) for _ in range(dec_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.feat_hw = None

    def encode(self, x):
        f = self.proj(self.backbone(x))           # B,d,h,w
        B, D, h, w = f.shape
        if self.collapse:
            f = f.mean(dim=2)                      # B,d,w
            mem = f.transpose(1, 2)
            if self.pos2d:
                mem = mem + sine_pos_1d(D, w, x.device)
            self.feat_hw = (1, w)
        else:
            mem = f.flatten(2).transpose(1, 2)     # B,h*w,d
            if self.pos2d:
                mem = mem + sine_pos_2d(D, h, w, x.device)
            self.feat_hw = (h, w)
        if self.encoder is not None:
            mem = self.encoder(mem)
        return mem

    def decode(self, tokens, memory, need_weights=False):
        L = tokens.size(1)
        x = self.embed(tokens) * math.sqrt(self.d) + sine_pos_1d(self.d, L, tokens.device)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device), 1)
        attn = None
        for i, layer in enumerate(self.layers):
            last = need_weights and i == len(self.layers) - 1
            x, w = layer(x, memory, causal, need_weights=last)
            if last:
                attn = w                            # B,L,S
        return self.head(self.norm(x)), attn

    def forward(self, x, targets):
        """Teacher forcing. targets: B,max_len+1 (ký tự..., EOS, PAD...)."""
        bos = torch.full((targets.size(0), 1), 1, dtype=torch.long, device=targets.device)
        inp = torch.cat([bos, targets[:, :-1]], 1)
        logits, _ = self.decode(inp, self.encode(x))
        return logits

    @torch.no_grad()
    def greedy(self, x, need_weights=False):
        """Trả về (token ids B,T), (xác suất từng bước B,T), (attention B,T,S hoặc None)."""
        if not need_weights and not self.training:
            return self.greedy_cached(x)
        memory = self.encode(x)
        B = x.size(0)
        tokens = torch.full((B, 1), 1, dtype=torch.long, device=x.device)
        probs, attn = [], None
        done = torch.zeros(B, dtype=torch.bool, device=x.device)
        for _ in range(self.max_len + 1):
            logits, a = self.decode(tokens, memory, need_weights)
            p = logits[:, -1].float().softmax(-1)
            conf, nxt = p.max(-1)
            tokens = torch.cat([tokens, nxt[:, None]], 1)
            probs.append(conf)
            attn = a
            done |= nxt == 2
            if done.all():
                break
        return tokens[:, 1:], torch.stack(probs, 1), attn

    @torch.no_grad()
    def greedy_cached(self, x):
        """Giải mã tham lam có cache K/V, cùng kết quả với đường chậm nhưng mỗi bước chỉ xử lý 1 token."""
        memory = self.encode(x)
        B, dev = x.size(0), x.device
        ckv = [layer.cross_kv(memory) for layer in self.layers]
        caches = [None] * len(self.layers)
        pe = sine_pos_1d(self.d, self.max_len + 1, dev)
        tok = torch.full((B,), 1, dtype=torch.long, device=dev)
        toks, probs = [], []
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for t in range(self.max_len + 1):
            h = (self.embed(tok) * math.sqrt(self.d) + pe[t]).unsqueeze(1)
            for i, layer in enumerate(self.layers):
                h, caches[i] = layer.step(h, caches[i], ckv[i])
            p = self.head(self.norm(h[:, 0])).float().softmax(-1)
            conf, tok = p.max(-1)
            toks.append(tok); probs.append(conf)
            done |= tok == 2
            if done.all():
                break
        return torch.stack(toks, 1), torch.stack(probs, 1), None


def build_model(kind, charset, **kw):
    if kind == "crnn":
        return CRNN(charset.ctc_classes)
    return PlateFormer(charset.attn_classes, **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
