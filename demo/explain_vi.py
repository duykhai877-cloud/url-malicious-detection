"""Diễn giải đóng góp SHAP bằng tiếng Việt."""
NUM = {
    "url_len": "Độ dài URL: {v:.0f} ký tự", "host_len": "Độ dài tên miền: {v:.0f} ký tự",
    "path_len": "Độ dài đường dẫn: {v:.0f} ký tự",
    "query_len": "Độ dài phần tham số: {v:.0f} ký tự",
    "n_dot": "Số dấu chấm: {v:.0f}", "n_hyphen": "Số dấu gạch ngang: {v:.0f}",
    "n_at": "Số ký tự @: {v:.0f}", "n_qmark": "Số dấu hỏi: {v:.0f}",
    "n_equal": "Số dấu bằng: {v:.0f}", "n_percent": "Số ký tự % (mã hóa): {v:.0f}",
    "n_slash": "Số dấu gạch chéo: {v:.0f}", "n_underscore": "Số dấu gạch dưới: {v:.0f}",
    "n_tilde": "Số dấu ~: {v:.0f}", "n_amp": "Số dấu &: {v:.0f}",
    "n_digits": "Số chữ số: {v:.0f}", "digit_ratio": "Tỉ lệ chữ số trong URL: {p:.0f}%",
    "entropy": "Độ ngẫu nhiên của URL (entropy): {v:.2f}",
    "host_entropy": "Độ ngẫu nhiên của tên miền (entropy): {v:.2f}",
    "host_digit_ratio": "Tỉ lệ chữ số trong tên miền: {p:.0f}%",
    "host_hyphens": "Số gạch ngang trong tên miền: {v:.0f}",
    "n_subdomains": "Số tên miền phụ: {v:.0f}", "path_depth": "Độ sâu thư mục: {v:.0f} cấp",
    "n_params": "Số tham số truy vấn: {v:.0f}",
    "longest_token": "Từ liền dài nhất: {v:.0f} ký tự",
    "n_keywords": "Số từ khóa nhạy cảm: {v:.0f}",
    "dom_len": "Độ dài tên miền chính: {v:.0f} ký tự",
    "dom_digits": "Số chữ số trong tên miền chính: {v:.0f}",
    "dom_hyphens": "Số gạch ngang trong tên miền chính: {v:.0f}",
    "dom_vowel_ratio": "Tỉ lệ nguyên âm trong tên miền chính: {p:.0f}%",
    "dom_max_consonant_run": "Chuỗi phụ âm liền dài nhất trong tên miền chính: {v:.0f}",
}
FLAG = {
    "is_ip": ("Dùng địa chỉ IP thay cho tên miền", "Có tên miền, không dùng IP trần"),
    "has_port": ("Chỉ định cổng (port) riêng", "Không chỉ định cổng riêng"),
    "is_shortener": ("Thuộc dịch vụ rút gọn link", "Không phải link rút gọn"),
    "has_punycode": ("Tên miền mã hóa Punycode (dễ giả mạo ký tự)", "Tên miền không dùng Punycode"),
    "kw_in_host": ("Từ khóa nhạy cảm nằm ngay trong tên miền",
                   "Tên miền không chứa từ khóa nhạy cảm"),
    "has_ext": ("Đường dẫn trỏ tới một tệp có đuôi", "Đường dẫn không trỏ tới tệp cụ thể"),
    "brand_any": ("Có tên thương hiệu hay bị giả mạo", "Không có tên thương hiệu hay bị giả mạo"),
    "brand_is_domain": ("Tên miền chính đúng là tên thương hiệu",
                        "Tên miền chính không phải tên thương hiệu"),
    "brand_in_domain": ("Tên thương hiệu bị ghép vào một tên miền khác",
                        "Tên miền chính không ghép tên thương hiệu"),
    "brand_in_sub": ("Tên thương hiệu nằm ở tên miền phụ", "Tên miền phụ không có tên thương hiệu"),
    "brand_in_path": ("Tên thương hiệu nằm trong đường dẫn", "Đường dẫn không có tên thương hiệu"),
    "brand_lookalike": ("Tên miền nhái tên thương hiệu (vd 0 thay o, sai 1 ký tự)",
                        "Tên miền không nhái tên thương hiệu"),
}


def describe(name, v):
    if name in FLAG:
        return FLAG[name][0 if v else 1]
    if name in NUM:
        return NUM[name].format(v=v, p=v * 100)
    if name.startswith("kw_"):
        return f"{'Có' if v else 'Không có'} từ khóa “{name[3:]}”"
    if name.startswith("ext_"):
        return f"{'Trỏ tới' if v else 'Không trỏ tới'} tệp .{name[4:]}"
    if name.startswith("tld="):
        t = name[4:]
        if t == "infrequent_sklearn":
            return "Đuôi tên miền hiếm gặp" if v else "Đuôi tên miền thuộc nhóm phổ biến"
        if t == "ip":
            return FLAG["is_ip"][0 if v else 1]
        return f"Đuôi tên miền {'là' if v else 'không phải'} .{t}"
    return name


def merge_ngrams(norm, items, max_len=18):
    """Gộp các n-gram chồng lên nhau trong URL thành một đoạn, cộng SHAP (SHAP có tính cộng)."""
    low, segs = norm.lower(), []
    for gram, s in sorted(items, key=lambda x: -abs(x[1])):
        i = low.find(gram)
        if i < 0:                       # sklearn gộp khoảng trắng nên có thể không khớp nguyên văn
            segs.append([0, 0, s, gram])
            continue
        j = i + len(gram)
        for g in segs:
            lo, hi = min(g[0], i), max(g[1], j)
            if i < g[1] and j > g[0] and (s > 0) == (g[2] > 0) and hi - lo <= max_len:
                g[0], g[1], g[2] = lo, hi, g[2] + s
                break
        else:
            segs.append([i, j, s, None])
    return [(g[3] or norm[g[0]:g[1]], g[2]) for g in segs]


def reasons(norm, names, values, shap, top=8):
    """Các lý do mạnh nhất. N-gram có mặt thì gộp theo đoạn, n-gram vắng mặt gộp một dòng."""
    out, absent, n_absent, present = [], 0.0, 0, []
    for n, v, s in zip(names, values, shap):
        if s == 0:
            continue
        if not n.startswith(("tfidf[", "tfidf_host[")):
            out.append({"feature": n, "value": float(v), "shap": float(s),
                        "text": describe(n, float(v))})
        elif v:
            present.append((n[n.index("[") + 1:-1], float(s)))
        else:
            absent += float(s)
            n_absent += 1
    out += [{"feature": f"tfidf[{g}]", "value": 1.0, "shap": s,
             "text": f"Chứa đoạn ký tự “{g}”"} for g, s in merge_ngrams(norm, present)]
    if n_absent:
        out.append({"feature": "tfidf (vắng mặt)", "value": 0.0, "shap": absent,
                    "text": f"Không thấy {n_absent} cụm ký tự khác mà mô hình có xét tới"})
    uniq = {}
    for r in out:                       # vd is_ip và tld=ip diễn giải giống nhau -> cộng lại
        if r["text"] in uniq:
            uniq[r["text"]]["shap"] += r["shap"]
        else:
            uniq[r["text"]] = r
    return sorted(uniq.values(), key=lambda r: -abs(r["shap"]))[:top]
