"""SASRec (모든 위치 loss). loss는 full CE, BCE(negative 1개, 원 논문), gBCE 중 고른다.

기본값은 작은 SASRec 설정이다.
early stopping은 입력의 사용자별 마지막 기록을 validation 정답으로 쓰고, 다시 학습하지 않고 그 가중치로 예측한다.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import ndcg_per_user

N_ITEMS = 46629  # book_id 0..46628, 모델 안에서는 +1 (0은 padding)
# 간격 구간을 쓸 때 입력 token은 구간 * GAP_M + 책이다
GAP_M = 1 << 16
# head 2개 이상이면 eval의 fast path가 왼쪽 padding 위치에서 NaN을 내고 그것이 예측까지 번진다
torch.backends.mha.set_fastpath_enabled(False)


class DIFBlock(nn.Module):
    """DIF-SR 블록(DIF-SR, SIGIR 2022). attention 점수는 ID 흐름과 attribute마다 따로 만든 Q/K의 합이고 V는 ID 흐름에서만 온다"""

    def __init__(self, d, heads, n_attr, dropout, ffn):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.aq = nn.ModuleList(nn.Linear(d, d) for _ in range(n_attr))
        self.ak = nn.ModuleList(nn.Linear(d, d) for _ in range(n_attr))
        self.ff = nn.Sequential(nn.Linear(d, d * ffn), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d * ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, attrs, causal, pad):
        B, L, d = h.shape
        split = lambda z: z.view(B, L, self.heads, d // self.heads).transpose(1, 2)
        x = self.n1(h)
        s = split(self.q(x)) @ split(self.k(x)).transpose(-1, -2)
        for q, k, a in zip(self.aq, self.ak, attrs):
            s = s + split(q(a)) @ split(k(a)).transpose(-1, -2)
        # padding만 보는 왼쪽 위치도 NaN이 나지 않게 -inf 대신 큰 음수로 가린다
        s = (s / (d // self.heads) ** 0.5).masked_fill(causal | pad[:, None, None, :], -1e9)
        out = (self.drop(s.softmax(-1)) @ split(self.v(x))).transpose(1, 2).reshape(B, L, d)
        h = h + self.drop(self.o(out))
        return h + self.drop(self.ff(self.n2(h)))


class SASRec(nn.Module):
    """attr_sizes를 주면 책 attribute를 쓴다. attr_mode가 in이면 입력 embedding에 더하고,
    inout이면 출력 embedding에도 더하며, dif면 DIF-SR 블록의 attribute별 Q/K로만 쓴다. 책별 attribute 번호 표는 set_attr로 준다.

    attr_gate는 attribute마다 학습 스칼라 가중, out_sep은 출력 쪽 ID와 attribute embedding을 따로 두고,
    attr_dim은 attribute embedding을 그 차원으로 두고 d로 올리며, id_drop은 학습 때 책 ID embedding을 그 확률로 0으로 두고,
    text_dim을 주면 고정 텍스트 표(set_text)를 2층 MLP로 줄여 attribute 합에 더한다."""

    def __init__(self, n_items=N_ITEMS, d=64, blocks=2, heads=1, max_len=100, dropout=0.2, ffn=1, gap_bins=0,
                 attr_sizes=None, attr_mode=None, attr_gate=False, out_sep=False, attr_dim=None, id_drop=0.0, text_dim=0):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        # 위치마다 간격 구간(1..gap_bins). gap_edges면 다음 책까지, hist_gap_edges면 앞 기록부터다
        self.gap = nn.Embedding(gap_bins + 1, d, padding_idx=0) if gap_bins else None
        self.attr_mode = attr_mode if attr_sizes else None
        ad = attr_dim or d
        self.attr = nn.ModuleList(nn.Embedding(n + 1, ad, padding_idx=0) for n in (attr_sizes or []))
        self.attr_proj = nn.Linear(ad, d, bias=False) if attr_dim else None
        self.attr_w = nn.Parameter(torch.ones(len(attr_sizes or []))) if attr_gate else None
        self.out_sep = out_sep
        if out_sep:
            self.item_out = nn.Embedding(n_items + 1, d, padding_idx=0)
            self.attr_out = nn.ModuleList(nn.Embedding(n + 1, ad, padding_idx=0) for n in (attr_sizes or []))
            self.attr_proj_out = nn.Linear(ad, d, bias=False) if attr_dim else None
        self.id_drop = id_drop
        self.register_buffer("attr_tab", torch.zeros(n_items + 1, len(attr_sizes or []), dtype=torch.long))
        self.text_mlp = nn.Sequential(nn.Linear(text_dim, d), nn.ReLU(), nn.Linear(d, d)) if text_dim else None
        self.register_buffer("text_tab", torch.zeros(n_items + 1, text_dim, dtype=torch.float16) if text_dim else None)
        # 학습 step마다 고른 ID 유지 표시(id_drop)와 TTA 잡음 폭(tnoise). 추론 기본값은 둘 다 없음
        self._keep, self.tnoise = None, 0.0
        self.drop = nn.Dropout(dropout)
        if self.attr_mode == "dif":
            self.blocks = nn.ModuleList(DIFBlock(d, heads, len(self.attr), dropout, ffn) for _ in range(blocks))
        else:
            layer = nn.TransformerEncoderLayer(d, heads, d * ffn, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.max_len = max_len
        outs = (self.item_out, *self.attr_out) if out_sep else ()
        for e in (self.item, self.pos, *self.attr, *outs) + ((self.gap,) if self.gap is not None else ()):
            nn.init.normal_(e.weight, std=0.02)

    def set_attr(self, table):
        """table은 book_id 순서의 (책 수, attribute 수) 정수 표(0은 없음)이고 padding 행(0)을 앞에 붙여 둔다"""
        pad = np.zeros((1, table.shape[1]), dtype=np.int64)
        self.attr_tab.copy_(torch.as_tensor(np.vstack([pad, table]).astype(np.int64)))

    def set_trans(self, idx, val, grp):
        """전이 기억. idx, val은 (무리 수, 책 수, 이웃 수)의 book_id 이웃과 log(1 + 가중 횟수)이고
        grp는 fit_predict users 순서의 사용자 무리 번호다. logit에 γ x Σ_j w_j val을 끝 3권의 이웃에 더한다"""
        dev = self.item.weight.device
        pad_i = np.full((idx.shape[0], 1, idx.shape[2]), -1)
        pad_v = np.zeros((val.shape[0], 1, val.shape[2]), dtype=np.float32)
        # 모델 안 책 번호는 book_id + 1이고 이웃이 없으면 0(padding 열)으로 둔다
        self.trans_idx = torch.as_tensor(np.concatenate([pad_i, idx], 1) + 1, device=dev)
        self.trans_val = torch.as_tensor(np.concatenate([pad_v, val], 1), device=dev)
        self.gamma = nn.Parameter(torch.zeros(1, device=dev))
        self.grp_seq = np.asarray(grp, dtype=np.int64)
        self._grp = None

    def trans_logit(self, logit, x, last=False):
        """logit(B, L, n) 또는 마지막 위치 logit(B, n)에 전이 기억 항을 더한다. self._grp는 행마다 사용자 무리 번호다"""
        if getattr(self, "trans_idx", None) is None or self._grp is None:
            return logit
        x = x % GAP_M
        g = self._grp[:, None]
        for j, w in enumerate(TG_W):
            s = torch.nn.functional.pad(x, (j, 0))[:, :x.size(1)]
            if last:
                s = s[:, -1:]
            nb, v = self.trans_idx[g, s], self.trans_val[g, s] * (s > 0)[..., None]
            src = self.gamma * w * v
            if last:
                logit.scatter_add_(1, nb[:, 0], src[:, 0])
            else:
                logit.scatter_add_(2, nb, src)
        return logit

    def set_graph(self, idx, val):
        """그래프 평활. idx, val은 (1, 책 수, 이웃 수)이고 출발 책별로 행 정규화한 Â로 E + β x Â E를 쓴다"""
        dev = self.item.weight.device
        i, v = idx[0], val[0]
        rows, cols = np.nonzero(i >= 0)
        w = v[rows, cols] / np.maximum(v.sum(1), 1e-12)[rows]
        n = self.item.num_embeddings
        ind = torch.as_tensor(np.vstack([rows + 1, i[rows, cols] + 1]), device=dev)
        self.graph = torch.sparse_coo_tensor(ind, torch.as_tensor(w, dtype=torch.float32, device=dev), (n, n)).coalesce()
        self.beta = nn.Parameter(torch.zeros(1, device=dev))

    def item_weight(self):
        """입력 쪽 책 embedding(그래프 평활이 있으면 E + β x Â E)"""
        w = self.item.weight
        if getattr(self, "graph", None) is not None:
            w = w + self.beta * torch.sparse.mm(self.graph, w)
        return w

    def set_text(self, table):
        """table은 book_id 순서의 (책 수, text_dim) 고정 텍스트 embedding이고 padding 행(0)을 앞에 붙여 둔다"""
        self.text_tab.copy_(torch.as_tensor(np.vstack([np.zeros((1, table.shape[1])), table]), dtype=torch.float16))

    def _attr_sum(self, idx, out=False):
        embs, proj = (self.attr_out, self.attr_proj_out) if out and self.out_sep else (self.attr, self.attr_proj)
        z = 0
        for j, e in enumerate(embs):
            v = e(self.attr_tab[idx, j])
            z = z + (v * self.attr_w[j] if self.attr_w is not None else v)
        if proj is not None:
            z = proj(z)
        if self.text_mlp is not None:
            z = z + self.text_mlp(self.text_tab[idx].float())
        return z

    def id_weight(self):
        """출력 쪽 ID embedding(attribute 몫을 뺀 점수용)"""
        w = self.item_out.weight if getattr(self, "out_sep", False) else self.item_weight()
        return w * self._keep if getattr(self, "_keep", None) is not None else w

    def out_weight(self):
        # GRURec은 SASRec.__init__을 거치지 않아 attr_mode가 없다
        if getattr(self, "attr_mode", None) == "inout":
            return self.id_weight() + self._attr_sum(torch.arange(self.item.num_embeddings, device=self.item.weight.device), out=True)
        return self.item.weight

    def encode(self, x):
        L = x.size(1)
        g, x = x // GAP_M, x % GAP_M
        scale = self.item.embedding_dim ** 0.5
        e = F.embedding(x, self.item_weight(), padding_idx=0) if getattr(self, "graph", None) is not None else self.item(x)
        if self._keep is not None:
            e = e * self._keep[x]
        if self.tnoise:
            # TTA TNoise: 원소마다 item embedding 표준편차의 tnoise배 폭 균등 잡음(TTA4SR, SIGIR 2025)
            e = e + (torch.rand_like(e) * 2 - 1) * self.tnoise * self.item.weight.std()
        h = e * scale + self.pos(torch.arange(L, device=x.device))
        if self.attr_mode in ("in", "inout"):
            h = h + self._attr_sum(x) * scale
        if self.gap is not None:
            h = h + self.gap(g)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        if self.attr_mode == "dif":
            attrs = [self.drop(e(self.attr_tab[x, j]) * scale) for j, e in enumerate(self.attr)]
            h = self.drop(h)
            for blk in self.blocks:
                h = blk(h, attrs, causal, x == 0)
        else:
            h = self.enc(self.drop(h), mask=causal, src_key_padding_mask=x == 0)
        return self.norm(h)  # (B, L, d)

    def forward(self, x, with_h=False):
        # ID dropout은 학습 step마다 책을 골라 입력과 출력에 같은 표시를 쓴다
        self._keep = ((torch.rand(self.item.num_embeddings, 1, device=x.device) >= self.id_drop).float()
                      if self.training and getattr(self, "id_drop", 0) > 0 else None)
        h = self.encode(x)
        logit = self.trans_logit(h @ self.out_weight().T, x)  # (B, L, n_items + 1)
        self._keep = None
        return (logit, h) if with_h else logit


class GRURec(SASRec):
    """GRU4Rec 계열 backbone. 입력과 출력 embedding을 공유하고 GRU 1층의 hidden을
    출력 공간으로 쓴다. 학습 loss와 sample은 SASRec과 같다."""

    def __init__(self, n_items=N_ITEMS, d=64, max_len=100, dropout=0.2, dropout_h=None, layers=1):
        nn.Module.__init__(self)
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        nn.init.normal_(self.item.weight, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.drop_h = nn.Dropout(dropout if dropout_h is None else dropout_h)
        self.gru = nn.GRU(d, d, layers, batch_first=True)
        self.max_len = max_len

    def encode(self, x):
        # 왼쪽 padding을 오른쪽으로 옮겨 실제 기록만 GRU에 넣고, 출력을 원래 자리로 되돌린다
        x = x % GAP_M
        L = x.size(1)
        n = (x > 0).sum(1)
        ar = torch.arange(L, device=x.device)
        fwd = (ar + (L - n).unsqueeze(1)) % L
        h = self.drop(self.item(x.gather(1, fwd)) * self.item.embedding_dim ** 0.5)
        packed = nn.utils.rnn.pack_padded_sequence(h, n.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
        return self.drop_h(out.gather(1, ((ar - (L - n).unsqueeze(1)) % L).unsqueeze(2).expand(-1, -1, out.size(2))))


def _ser_neighbors(lf, yf, ser):
    """위치마다 정답과 같은 시리즈 키의 다른 책 logit 합과 개수. 이미 본 책(-1e4로 가림)은 뺀다"""
    code, ptr, members = ser
    g = code[yf]
    cnt = torch.where(g > 0, ptr[g + 1] - ptr[g], torch.zeros_like(g))
    rows = torch.repeat_interleave(torch.arange(len(yf), device=lf.device), cnt)
    off = torch.arange(len(rows), device=lf.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    cols = members[torch.repeat_interleave(ptr[g], cnt) + off]
    vals = lf[rows, cols]
    keep = (cols != yf[rows]) & (vals > -1e3)
    tot = torch.zeros(len(yf), device=lf.device).index_add_(0, rows[keep], vals[keep])
    n = torch.zeros(len(yf), device=lf.device).index_add_(0, rows[keep], torch.ones_like(vals[keep]))
    return tot, n


def _loss(model, x, y, loss, n_neg, t, mask_seen=False, ls=0.0, aap=0.0, aap_cols=(), ser=None, ser_ls=0.0):
    if loss == "ce":
        logit, h = model(x, with_h=True)
        if mask_seen:
            # 위치 t에서 그때까지 입력에 나온 책(정답이 될 수 없음)을 분모에서 뺀다. 0열(padding)도 함께 가려진다
            L = x.size(1)
            idx = (x % GAP_M).unsqueeze(1).expand(-1, L, -1).masked_fill(
                torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1), 0)
            logit = logit.scatter(2, idx, -1e4)
        lf, yf = logit.flatten(0, 1), y.flatten()
        if ser_ls > 0:
            # 시리즈 이웃 label smoothing: ε을 정답과 같은 시리즈의 다른 책에 고르게 나눈다. lse는 CE + 정답 logit으로 얻는다
            ce = F.cross_entropy(lf, yf, ignore_index=0, reduction="none")
            tot, n = _ser_neighbors(lf, yf, ser)
            lse = ce + lf.gather(1, yf[:, None])[:, 0]
            has = (yf > 0) & (n > 0)
            ce = torch.where(has, (1 - ser_ls) * ce + ser_ls * (lse - tot / n.clamp(min=1)), ce)
            out = ce[yf > 0].mean()
        else:
            out = F.cross_entropy(lf, yf, ignore_index=0, label_smoothing=ls)
        if aap > 0:
            # AAP: 다음 책의 attribute를 attribute embedding 행렬로 full softmax 예측(DIF-SR, SIGIR 2022)
            hf = h.flatten(0, 1)
            embs, proj = (model.attr_out, model.attr_proj_out) if model.out_sep else (model.attr, model.attr_proj)
            for j in aap_cols:
                w = embs[j].weight * (model.attr_w[j] if model.attr_w is not None else 1)
                w = proj(w) if proj is not None else w
                out = out + aap / len(aap_cols) * F.cross_entropy(hf @ w.T, model.attr_tab[yf, j], ignore_index=0)
        return out
    # 패딩이 아닌 위치만, negative는 1..n_items에서 uniform (정답과 겹치는 경우는 무시)
    m = y > 0
    h, yp = model.encode(x)[m], y[m]
    W = model.out_weight()
    pos = (h * W[yp]).sum(-1)
    neg = torch.randint(1, W.size(0), (len(yp), n_neg), device=x.device)
    neg = torch.einsum("nd,nkd->nk", h, W[neg])
    beta = 1.0
    if loss == "gbce":
        a = n_neg / (W.size(0) - 2)
        beta = a * (t * (1 - 1 / a) + 1 / a)
    return -(beta * F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()


def _pad_left(seqs, L):
    out = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-L:]
        if len(s):
            out[i, -len(s):] = s
    return out


def _tmask(seqs, L, sigma, rng):
    """TTA TMask-R: 입력 끝 L개 중 마지막 책을 남기고 비율 sigma만큼 지운다(TTA4SR, SIGIR 2025)"""
    out = []
    for s in seqs:
        s = s[-L:]
        if len(s) > 1:
            drop = rng.random(len(s) - 1) < sigma
            s = np.r_[s[:-1][~drop], s[-1:]]
        out.append(s)
    return out


@torch.no_grad()
def _cand_logprob(model, seqs, seen, device, cand, bs=512):
    """사용자마다 catalog 전체 logit의 log-softmax(pad와 본 책 제외)에서 cand의 책 값을 꺼낸다(a2full)."""
    model.eval()
    out = []
    for i in range(0, len(seqs), bs):
        x = torch.from_numpy(_pad_left(seqs[i:i + bs], model.max_len)).to(device)
        if getattr(model, "trans_idx", None) is not None:
            model._grp = torch.as_tensor(model.grp_seq[i:i + bs], device=device)
        logit = model.trans_logit((torch.nan_to_num(model.encode(x)[:, -1]) @ model.out_weight().T).float(), x, last=True)
        logit[:, 0] = -torch.inf
        for j, s in enumerate(seen[i:i + bs]):
            logit[j, s] = -torch.inf
        lp = torch.log_softmax(logit, dim=1)
        for j, c in enumerate(cand[i:i + bs]):
            out.append(lp[j, torch.from_numpy(np.asarray(c, dtype=np.int64) + 1).to(device)].cpu().numpy())
    return out


@torch.no_grad()
def _predict(model, seqs, seen, device, bs=512, k=20, scores=False, tta=None, split=False):
    """tta는 dict(kind=mask|noise, sigma, m, w0)이다. 원래 logit에 w0, 변형 m개 평균에 1 - w0을 곱해 더한다(w0이 None이면 1/(m + 1)).
    split이면 상위 k개의 ID 몫 logit(사용자 표현과 출력 ID embedding의 곱)도 낸다(logit 나누기)"""
    model.eval()
    out, val, idv = [], [], []
    rng = np.random.default_rng(0)
    for i in range(0, len(seqs), bs):
        part = seqs[i:i + bs]
        x = torch.from_numpy(_pad_left(part, model.max_len)).to(device)
        # 입력이 빈 사용자(첫 등장 둥지가 하나뿐인 사용자의 validation 입력)는 attention이 모두 가려져 NaN이다
        h = torch.nan_to_num(model.encode(x)[:, -1])
        if getattr(model, "trans_idx", None) is not None:
            model._grp = torch.as_tensor(model.grp_seq[i:i + bs], device=device)
        logit = model.trans_logit(h @ model.out_weight().T, x, last=True)
        if tta:
            m, w0 = tta["m"], tta.get("w0") or 1 / (tta["m"] + 1)
            acc = torch.zeros_like(logit)
            for _ in range(m):
                if tta["kind"] == "mask":
                    xv = torch.from_numpy(_pad_left(_tmask(part, model.max_len, tta["sigma"], rng), model.max_len)).to(device)
                else:
                    xv, model.tnoise = x, tta["sigma"]
                acc += model.encode(xv)[:, -1] @ model.out_weight().T
                model.tnoise = 0.0
            logit = w0 * logit + (1 - w0) * acc / m
        logit[:, 0] = -torch.inf
        for j, s in enumerate(seen[i:i + bs]):
            logit[j, s] = -torch.inf
        top = logit.topk(k)
        out.append(top.indices.cpu().numpy() - 1)
        val.append(top.values.cpu().numpy())
        if split:
            idv.append((h @ model.id_weight().T).gather(1, top.indices).cpu().numpy())
    if split:
        return np.concatenate(out), np.concatenate(val), np.concatenate(idv)
    return (np.concatenate(out), np.concatenate(val)) if scores else np.concatenate(out)


# 전이 기억 끝 j번째 책 가중 1/j
TG_W = (1.0, 0.5, 1 / 3)


def _rows(train, L, sample, rng):
    """학습 샘플. last는 사용자당 마지막 L + 1개, window는 그 앞부분도 L칸씩 끊어 더하고,
    prefix는 epoch마다 사용자당 무작위 길이의 앞부분 하나를 더한다."""
    rows = [s[-(L + 1):] for s in train if len(s) >= 2]
    ids = [i for i, s in enumerate(train) if len(s) >= 2]
    if sample == "window":
        for i, s in enumerate(train):
            for end in range(len(s) - L, 1, -L):
                rows.append(s[max(0, end - (L + 1)):end])
                ids.append(i)
    elif sample == "prefix":
        for i, s in enumerate(train):
            if len(s) >= 3:
                c = rng.integers(2, len(s))
                rows.append(s[:c][-(L + 1):])
                ids.append(i)
    return rows, np.array(ids, dtype=np.int64)


def gap_bins_of(hist, edges):
    """hist 행마다 같은 사용자의 다음 행까지 간격(초)의 구간 번호 1..len(edges)+1. edges는 안쪽 경계이고 구간은
    오른쪽 끝을 포함한다(경계 0이면 같은 시각이 1번). 사용자 마지막 행은 0."""
    u, ts = hist["user_id"].to_numpy(), hist["ts"].to_numpy()
    same = np.r_[u[1:] == u[:-1], False]
    gap = np.r_[ts[1:] - ts[:-1], 0]
    return np.where(same, np.searchsorted(edges, gap, side="left") + 1, 0).astype(np.int64)


def prev_gap_bins_of(hist, edges):
    """hist 행마다 같은 사용자의 앞 행부터의 간격(초)의 구간 번호 1..len(edges)+1. 경계 0이면 같은 시각(동률 묶음)이 1번이고
    사용자 첫 행은 0이다. 마지막 위치까지 모두 입력에 있는 값만 쓴다"""
    u, ts = hist["user_id"].to_numpy(), hist["ts"].to_numpy()
    same = np.r_[False, u[1:] == u[:-1]]
    gap = np.r_[0, ts[1:] - ts[:-1]]
    return np.where(same, np.searchsorted(edges, gap, side="left") + 1, 0).astype(np.int64)


def fit_predict(hist, users, device="cuda", max_epochs=50, patience=5, bs=128, lr=1e-3, log=print,
                loss="ce", n_neg=1, t=0.75, k=20, scores=False, sample="last", wd=0.0, mask_seen=False, ls=0.0,
                micro=128, gap_edges=None, last_bins=None, loss_bins=None, arch="sasrec", hist_gap_edges=None,
                attr_table=None, attr_mode=None, text_init=None, text_table=None, aap=0.0, aap_cols=(), ser_ls=0.0,
                tta=None, split=False, return_model=False, cand=None, tg_mode=None, tg_idx=None, tg_val=None, tg_grp=None,
                daa_k=None, **model_kw):
    """hist의 순서대로 학습하고 users의 다음 책 top-k(book_id)를 낸다. scores면 (top-k, logit)을 낸다.

    sample은 학습 샘플 구성(_rows), model_kw는 SASRec 인자(d, max_len, dropout, ffn 등)이고
    arch가 gru면 GRURec 인자(d, max_len, dropout, dropout_h, layers)다.
    wd가 0보다 크면 AdamW, mask_seen은 학습 CE에서 이미 입력에 나온 책을 빼고, ls는 label smoothing이다.
    bs가 micro보다 크면 micro개씩 gradient를 모아 한 번에 갱신한다.
    gap_edges(초, 안쪽 경계)를 주면 위치마다 다음 책까지 간격 구간을 입력 token에 넣고(gap_bins를 함께 준다),
    last_bins(사용자별 마지막 위치 구간 배열의 목록)마다 예측을 내 목록으로 돌려준다.
    loss_bins를 주면 다음 책까지 간격 구간이 그 안에 드는 위치만 학습 loss에 넣는다.
    hist_gap_edges를 주면 위치마다 앞 기록부터의 간격 구간을 입력 token에 넣는다(gap_edges와 함께 쓰지 않는다).
    attr_table(book_id 순서의 attribute 번호 표)과 attr_mode(in, inout, dif)를 주면 책 attribute를 쓴다.
    text_init(book_id 순서 (책 수, d))은 item ID embedding 초기값, text_table(book_id 순서 (책 수, 차원))은 고정 텍스트
    adapter 입력이고, aap는 aap_cols 열 attribute 예측 보조 loss 가중, ser_ls는 attr_table 0열(시리즈 키) 이웃 label smoothing이다.
    tta(이름과 _predict tta 설정의 목록)를 주면 원래 예측과 변형 예측의 dict({"none": ..., 이름: ...})를 내고,
    split이면 (top-k, logit, ID 몫 logit)을 낸다.
    return_model이면 (예측, best, 학습을 끝낸 모델)을 낸다(문맥 표현 저장).
    cand(users 순서의 사용자마다 book_id 배열)를 주면 (예측, best, 후보 log-softmax 목록)을 낸다(a2full).
    daa_k를 주면 학습 target을 위치마다 행 안 다음 daa_k개 기록(행 끝에서는 남은 만큼) 중 무작위 하나로 둔다(DenseAA).
    """
    u, b = hist["user_id"].to_numpy(), hist["book_id"].to_numpy() + 1
    assert gap_edges is None or hist_gap_edges is None
    if gap_edges is not None:
        b = b + gap_bins_of(hist, gap_edges) * GAP_M
    if hist_gap_edges is not None:
        b = b + prev_gap_bins_of(hist, hist_gap_edges) * GAP_M
        model_kw["gap_bins"] = len(hist_gap_edges) + 1
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    by_user = dict(zip(u[start], np.split(b, start[1:])))
    seq = [by_user[x] for x in users]
    train, val_y = [s[:-1] for s in seq], np.array([s[-1] % GAP_M - 1 for s in seq])
    seen_val = [s[:-1] % GAP_M for s in seq]
    seen_full = [s % GAP_M for s in seq]
    keep = None if loss_bins is None else torch.tensor(sorted(loss_bins), device=device)

    if attr_table is not None:
        model_kw.update(attr_sizes=[int(c.max()) for c in attr_table.T], attr_mode=attr_mode)
    if text_table is not None:
        model_kw["text_dim"] = text_table.shape[1]
    model = (GRURec if arch == "gru" else SASRec)(**model_kw).to(device)
    if attr_table is not None:
        model.set_attr(attr_table)
    if text_table is not None:
        model.set_text(text_table)
    # g4는 사용자 무리를 뺀 전이 기억, g1은 그래프 평활. 옵티마이저보다 먼저 학습 scalar를 만든다
    if tg_mode == "g4":
        model.set_trans(tg_idx, tg_val, tg_grp)
    elif tg_mode == "g1":
        model.set_graph(tg_idx, tg_val)
    if text_init is not None:
        with torch.no_grad():
            model.item.weight[1:] = torch.as_tensor(text_init, dtype=torch.float32, device=device)
    ser = None
    if ser_ls > 0:
        # 시리즈 키 번호(0은 없음)별 책 목록. 모델 안 책 번호는 book_id + 1이다
        code = np.r_[0, attr_table[:, 0]].astype(np.int64)
        order = np.argsort(code, kind="stable")
        ptr = np.searchsorted(code[order], np.arange(code.max() + 2))
        ser = tuple(torch.as_tensor(a, device=device) for a in (code, ptr, order))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd) if wd > 0 else torch.optim.Adam(model.parameters(), lr=lr)
    L = model.max_len
    rng = np.random.default_rng(0)
    best, best_state, wait = -1.0, None, 0
    for ep in range(max_epochs):
        rows, row_ids = _rows(train, L, sample, rng)
        model.train()
        perm = np.random.permutation(len(rows))
        total = 0.0
        for i in range(0, len(perm), bs):
            b = _pad_left([rows[j] for j in perm[i:i + bs]], L + 1)
            opt.zero_grad()
            for c in range(0, len(b), micro):
                x = torch.from_numpy(b[c:c + micro, :-1]).to(device)
                y = torch.from_numpy(b[c:c + micro, 1:] % GAP_M).to(device)
                if daa_k:
                    # 위치 i의 target은 행의 i + o번째 책, o는 1부터 min(daa_k, L - i)까지 균등
                    pos = torch.arange(L, device=device)
                    span = torch.clamp(L - pos, max=daa_k)
                    o = 1 + (torch.rand(x.shape, device=device) * span).long().clamp(max=span - 1)
                    y = torch.from_numpy(b[c:c + micro] % GAP_M).to(device).gather(1, pos + o)
                y = torch.where(x == 0, torch.zeros_like(y), y)
                if getattr(model, "trans_idx", None) is not None:
                    model._grp = torch.as_tensor(model.grp_seq[row_ids[perm[i:i + bs][c:c + micro]]], device=device)
                if keep is not None:
                    y = torch.where(torch.isin(x // GAP_M, keep), y, torch.zeros_like(y))
                l = _loss(model, x, y, loss, n_neg, t, mask_seen, ls, aap, aap_cols, ser, ser_ls) * (len(x) / len(b))
                l.backward()
                total += l.item()
            opt.step()
        score = ndcg_per_user(_predict(model, train, seen_val, device), val_y).mean()
        log(f"epoch {ep + 1} loss {total / (len(perm) / bs):.4f} val ndcg20 {score:.4f}")
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    for nm in ("gamma", "beta"):
        if hasattr(model, nm):
            log(f"{nm} {getattr(model, nm).item():.4f}")
    if cand is not None:
        return (_predict(model, seq, seen_full, device, k=k, scores=scores, split=split), best,
                _cand_logprob(model, seq, seen_full, device, cand))
    if return_model:
        return _predict(model, seq, seen_full, device, k=k, scores=scores, split=split), best, model
    if tta:
        res = {"none": _predict(model, seq, seen_full, device, k=k, scores=scores, split=split)}
        for name, cfg in tta:
            res[name] = _predict(model, seq, seen_full, device, k=k, scores=scores, tta=cfg)
        return res, best
    if last_bins is None:
        return _predict(model, seq, seen_full, device, k=k, scores=scores, split=split), best
    outs = []
    for lb in last_bins:
        sq = [np.r_[s[:-1], s[-1] % GAP_M + int(g) * GAP_M] for s, g in zip(seq, lb)]
        outs.append(_predict(model, sq, seen_full, device, k=k, scores=scores))
    return outs, best
