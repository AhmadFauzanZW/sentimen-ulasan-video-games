"""Logistic Regression L2 biner di GPU (PyTorch) untuk matriks TF-IDF sparse.

Fungsi tujuan sama dengan sklearn.linear_model.LogisticRegression:
    min_w,b  0.5 * ||w||^2 + C * sum_i s_i * logloss_i
dengan s_i = bobot kelas ("balanced") dan intersep tidak dikenai penalti. Optimasi
memakai L-BFGS full-batch, sehingga satu iterasi hanya dua perkalian sparse-dense
(X @ w dan X.T @ r) yang sangat cepat di GPU. Hasil akhir bisa diubah menjadi
LogisticRegression sklearn biasa lewat `to_sklearn()`, jadi model yang disimpan
tidak membutuhkan torch saat inference.
"""
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression


def _csr_to_torch(X: sp.csr_matrix, device):
    X = X.tocsr()
    return torch.sparse_csr_tensor(
        torch.from_numpy(X.indptr.astype(np.int64)),
        torch.from_numpy(X.indices.astype(np.int64)),
        torch.from_numpy(X.data.astype(np.float32)),
        size=X.shape, dtype=torch.float32,
    ).to(device)


class GPULogisticRegression:
    def __init__(self, C=1.0, class_weight="balanced", max_iter=200, tol=1e-6,
                 device=None, chunk_rows=250_000, verbose=False):
        self.C, self.class_weight, self.max_iter, self.tol = C, class_weight, max_iter, tol
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.chunk_rows, self.verbose = chunk_rows, verbose

    # ---- helper -------------------------------------------------------------
    def _chunks(self, X):
        """Pecah X menjadi blok baris; blok dipindahkan ke GPU sekali saja dan dipakai ulang."""
        return [_csr_to_torch(X[i:i + self.chunk_rows], self.device)
                for i in range(0, X.shape[0], self.chunk_rows)]

    @staticmethod
    def _spmv(Xc, v):
        return (Xc @ v.unsqueeze(1)).squeeze(1)

    # ---- API ----------------------------------------------------------------
    def fit(self, X, y):
        y = np.asarray(y).astype(np.float32)
        n, d = X.shape
        if self.class_weight == "balanced":
            n_pos = float(y.sum()); n_neg = n - n_pos
            s = np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg)).astype(np.float32)
        else:
            s = np.ones(n, dtype=np.float32)
        S = float(s.sum())
        blocks = self._chunks(X)
        offs = np.arange(0, n, self.chunk_rows)
        yt = torch.from_numpy(y).to(self.device).double(); st = torch.from_numpy(s).to(self.device).double()
        # blok transpose dibangun sekali (CSR dari X.T) supaya X.T @ r juga cepat
        blocks_t = [_csr_to_torch(X[o:o + self.chunk_rows].T.tocsr(), self.device) for o in offs]

        # parameter dan akumulasi loss/gradien float64 supaya line search tidak terganggu
        # derau float32; hanya perkalian sparse-nya yang float32
        w = torch.zeros(d, device=self.device, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, device=self.device, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=self.max_iter, max_eval=int(self.max_iter * 1.25),
                                tolerance_grad=self.tol, tolerance_change=1e-9,
                                history_size=20, line_search_fn="strong_wolfe")
        reg = 1.0 / (self.C * S)

        def closure():
            opt.zero_grad()
            with torch.no_grad():
                wd, bd = w.detach(), b.detach()
                w32 = wd.float()
                loss = torch.zeros((), device=self.device, dtype=torch.float64)
                gw = torch.zeros_like(wd); gb = torch.zeros_like(bd)
                for o, Xc, Xt in zip(offs, blocks, blocks_t):
                    m = Xc.shape[0]
                    z = self._spmv(Xc, w32).double() + bd
                    yc, sc = yt[o:o + m], st[o:o + m]
                    loss += (sc * (torch.nn.functional.softplus(z) - yc * z)).sum()
                    r = sc * (torch.sigmoid(z) - yc)
                    gw += self._spmv(Xt, r.float()).double(); gb += r.sum()
                f = loss / S + 0.5 * reg * (wd @ wd)
                w.grad = gw / S + reg * wd
                b.grad = gb / S
            return f

        opt.step(closure)
        self.n_iter_ = opt.state[opt._params[0]]["n_iter"]
        self.coef_ = w.detach().cpu().numpy()[None, :].copy()
        self.intercept_ = b.detach().cpu().numpy().copy()
        self.classes_ = np.array([0, 1])
        del blocks, blocks_t
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def decision_function(self, X):
        return np.asarray(X @ self.coef_[0].astype(np.float32)).ravel() + self.intercept_[0]

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def to_sklearn(self, C=None):
        """Ubah menjadi LogisticRegression sklearn (tanpa dependensi torch)."""
        m = LogisticRegression(C=self.C if C is None else C, class_weight=self.class_weight)
        m.classes_ = self.classes_
        m.coef_ = self.coef_.copy()
        m.intercept_ = self.intercept_.copy()
        m.n_features_in_ = self.coef_.shape[1]
        m.n_iter_ = np.array([self.n_iter_])
        return m
