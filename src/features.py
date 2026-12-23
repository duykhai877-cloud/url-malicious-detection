"""Đặc trưng thủ công + TF-IDF ký tự. UrlFeaturizer fit trên train, lưu lại cho demo."""
import math
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from config import SEED
from urltools import host_parts, is_ip, normalize_url, split_url

CHARS = {"dot": ".", "hyphen": "-", "at": "@", "qmark": "?", "equal": "=", "percent": "%",
         "slash": "/", "underscore": "_", "tilde": "~", "amp": "&"}
KEYWORDS = ["login", "signin", "verify", "secure", "account", "update", "bank", "paypal",
            "confirm", "webscr", "password", "support", "service", "billing", "wallet",
            "free", "bonus", "admin"]
EXTS = ["exe", "php", "zip", "apk", "html", "htm", "asp", "aspx", "js", "jsp", "cgi", "pdf",
        "doc", "rar", "jar", "sh", "bin", "scr", "dll", "jpg", "png"]
SHORTENERS = {"bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly", "adf.ly",
              "rebrand.ly", "cutt.ly", "tiny.cc", "rb.gy", "shorturl.at", "bit.do", "v.gd",
              "s.id", "t.ly", "lnkd.in", "qrco.de", "shorte.st", "bl.ink", "soo.gd", "x.co",
              "tr.im", "clck.ru", "u.to"}
_EXT = re.compile(r"\.([a-z0-9]{1,5})$")

BASE = (["url_len", "host_len", "path_len", "query_len"]
        + [f"n_{k}" for k in CHARS]
        + ["n_digits", "digit_ratio", "entropy", "host_entropy", "host_digit_ratio",
           "host_hyphens", "n_subdomains", "path_depth", "n_params", "longest_token",
           "is_ip", "has_port", "is_shortener", "has_punycode", "n_keywords",
           "kw_in_host", "has_ext"])
# v3: thương hiệu hay bị giả mạo. Danh sách chọn theo hiểu biết chung, KHÔNG lấy từ dữ liệu test.
BRANDS = ["paypal", "apple", "icloud", "microsoft", "outlook", "hotmail", "office365", "google",
          "gmail", "amazon", "facebook", "instagram", "whatsapp", "netflix", "ebay", "dropbox",
          "adobe", "linkedin", "twitter", "yahoo", "chase", "wellsfargo", "bankofamerica",
          "citibank", "hsbc", "santander", "barclays", "dhl", "fedex", "usps", "steam",
          "battle.net", "blizzard", "coinbase", "binance", "metamask", "docusign", "wetransfer",
          "alibaba", "mastercard"]
_GLYPH = str.maketrans("013457", "oleast")
_VOWEL = set("aeiou")
DOMAIN_NAMES = ["brand_any", "brand_is_domain", "brand_in_domain", "brand_in_sub",
                "brand_in_path", "brand_lookalike", "dom_len", "dom_digits", "dom_hyphens",
                "dom_vowel_ratio", "dom_max_consonant_run"]
MANUAL_NAMES = (BASE + [f"kw_{k}" for k in KEYWORDS] + [f"ext_{e}" for e in EXTS]
                + DOMAIN_NAMES)


def _within1(a, b):
    """Khoảng cách Levenshtein giữa a và b có bằng đúng 1 không."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    return a[i + (len(a) == len(b)):] == b[i + 1:]


def domain_row(norm, host, sub, path, query):
    """Thương hiệu đặt sai chỗ, tên miền nhái, cấu trúc nhãn tên miền chính."""
    _, reg, tld = host_parts(host)
    label = reg[: -len(tld) - 1] if reg.endswith("." + tld) else reg
    low, rest = norm.lower(), (path + "?" + query).lower()
    brands = [b for b in BRANDS if b in low]
    is_dom = any(label == b or reg == b for b in brands)
    look = (not brands and len(label) >= 4
            and any(b in label.translate(_GLYPH) or (len(b) >= 5 and _within1(label, b))
                    for b in BRANDS))
    runs = re.findall(r"[b-df-hj-np-tv-z]+", label)
    return [bool(brands), is_dom,
            any(b in label and label != b for b in brands),
            any(b in sub for b in brands),
            any(b in rest for b in brands), look,
            len(label), sum(c.isdigit() for c in label), label.count("-"),
            sum(c in _VOWEL for c in label) / max(len(label), 1),
            max(map(len, runs), default=0)]


def _entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def manual_row(norm):
    """URL đã chuẩn hóa -> (danh sách giá trị theo MANUAL_NAMES, tld). Mọi giá trị >= 0."""
    host, port, path, query = split_url(norm)
    sub, _, tld = host_parts(host)
    low = norm.lower()
    digits = sum(c.isdigit() for c in norm)
    last = path.rsplit("/", 1)[-1].lower()
    m = _EXT.search(last)
    ext = m.group(1) if m else ""
    kws = [k in low for k in KEYWORDS]
    row = [len(norm), len(host), len(path), len(query)]
    row += [norm.count(c) for c in CHARS.values()]
    row += [digits, digits / max(len(norm), 1), _entropy(norm), _entropy(host),
            sum(c.isdigit() for c in host) / max(len(host), 1), host.count("-"),
            len(sub.split(".")) if sub else 0, path.count("/"),
            query.count("&") + 1 if query else 0,
            max(map(len, re.split(r"[\W_]+", norm)), default=0),
            is_ip(host), port.isdigit(), host in SHORTENERS, "xn--" in host, sum(kws),
            any(k in host for k in KEYWORDS), bool(ext)]
    row += kws
    row += [ext == e for e in EXTS]
    row += domain_row(norm, host, sub, path, query)
    return row, tld


class UrlFeaturizer:
    """transform() -> CSR float32: [thủ công | TLD one-hot | TF-IDF URL | TF-IDF host]."""

    def __init__(self, max_tfidf=8000, vocab_sample=150_000, max_tld=80, max_host_tfidf=3000,
                 extended=True, lower=False):
        # v4: nguồn mới khác nhau về hoa/thường (urlhaus_filter toàn chữ thường), nên hạ hết về
        # chữ thường để mô hình không học dấu vết của nguồn
        self.lower = lower
        self.extended = extended  # False: bộ đặc trưng v2 (không có đặc trưng thương hiệu, TF-IDF host)
        self.max_tfidf, self.vocab_sample, self.max_tld = max_tfidf, vocab_sample, max_tld
        self.max_host_tfidf = max_host_tfidf

    @staticmethod
    def manual(norms):
        rows, tlds = zip(*map(manual_row, norms))
        return np.asarray(rows, np.float32), np.asarray(tlds, object).reshape(-1, 1)

    def _prep(self, norms):
        return [u.lower() for u in norms] if getattr(self, "lower", False) else list(norms)

    def fit(self, norms):
        norms = self._prep(norms)
        _, tlds = self.manual(norms)
        self.ohe = OneHotEncoder(max_categories=self.max_tld, dtype=np.float32,
                                 handle_unknown="infrequent_if_exist").fit(tlds)
        kw = dict(analyzer="char", ngram_range=(3, 5), lowercase=True, sublinear_tf=True,
                  dtype=np.float32)
        # Chọn từ vựng trên mẫu con của train để tiết kiệm RAM, IDF tính trên toàn bộ train.
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(norms), min(self.vocab_sample, len(norms)), replace=False)
        vocab = TfidfVectorizer(max_features=self.max_tfidf, **kw).fit(
            [norms[i] for i in idx]).vocabulary_
        self.tfidf = TfidfVectorizer(vocabulary=vocab, **kw).fit(norms)
        manual_names = MANUAL_NAMES if self.extended else MANUAL_NAMES[:-len(DOMAIN_NAMES)]
        self.names = (manual_names
                      + [n.replace("x0_", "tld=") for n in self.ohe.get_feature_names_out()]
                      + [f"tfidf[{t}]" for t in self.tfidf.get_feature_names_out()])
        if self.extended:
            # v3: TF-IDF riêng cho host, để n-gram của tên miền không bị phần đường dẫn lấn át
            hosts = [self.host(u) for u in norms]
            vocab = TfidfVectorizer(max_features=self.max_host_tfidf, **kw).fit(
                [hosts[i] for i in idx]).vocabulary_
            self.tfidf_host = TfidfVectorizer(vocabulary=vocab, **kw).fit(hosts)
            self.names += [f"tfidf_host[{t}]" for t in self.tfidf_host.get_feature_names_out()]
        self.n_numeric = len(manual_names)
        self.n_manual = self.n_numeric + len(self.ohe.get_feature_names_out())
        return self

    @staticmethod
    def host(norm):
        return split_url(norm)[0]

    def transform(self, norms):
        norms = self._prep(norms)
        man, tlds = self.manual(norms)
        man = man[:, :self.n_numeric]            # bộ đặc trưng v2: chỉ 70 cột thủ công đầu
        parts = [sp.csr_matrix(man), self.ohe.transform(tlds), self.tfidf.transform(norms)]
        if hasattr(self, "tfidf_host"):          # featurizer v1/v2 không có phần này
            parts.append(self.tfidf_host.transform([self.host(u) for u in norms]))
        return sp.hstack(parts, format="csr", dtype=np.float32)

    def transform_raw(self, urls):
        """Dùng cho demo: nhận URL thô."""
        return self.transform([normalize_url(u) for u in urls])
