"use strict";
const $ = id => document.getElementById(id);
const CLASSES = ["benign", "phishing", "malware", "defacement"];
const INFO = {
  benign: ["An toàn", "Không thấy dấu hiệu độc hại trong chuỗi URL. Đây không phải bảo đảm tuyệt đối."],
  phishing: ["Phishing", "Có dấu hiệu giả mạo để lừa lấy tài khoản. Đừng nhập thông tin."],
  malware: ["Malware", "Giống URL phát tán mã độc. Đừng mở hoặc tải tệp từ đây."],
  defacement: ["Defacement", "Giống trang web bị chiếm quyền và thay đổi nội dung."],
};
// Chuỗi minh họa: dùng tên miền/IP dành riêng cho tài liệu (example.*, 203.0.113.0/24).
const SAMPLES = [
  ["Bài Wikipedia", "https://en.wikipedia.org/wiki/Machine_learning"],
  ["Giả trang đăng nhập", "http://paypal.com.account-verify.example.com/webscr/login.php?cmd=_login-run&dispatch=5885d80a13c0db1f"],
  ["IP kèm tệp .exe", "http://203.0.113.45:48211/bins/update.exe"],
  ["Tham số Joomla", "http://www.example.org/index.php?option=com_content&view=article&id=54&Itemid=33"],
  ["Cửa hàng trực tuyến", "https://www.example.com/products/running-shoes/mens-trail-42"],
];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const wait = ms => new Promise(r => setTimeout(r, calm ? 0 : ms));
const pct = p => (p * 100).toFixed(1) + "%";
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;      // luôn dùng textContent: URL là dữ liệu không tin cậy
  if (cls) e.className = cls;
  return e;
};

/* ---------- log ---------- */
const log = $("log");
const say = (text, cls) => log.append(el("span", text + "\n", cls));
async function step(title, lines, ms) {
  say("> " + title, "hd");
  await wait(260);
  for (const l of lines) { say("  " + l); await wait(110); }
  if (ms != null) say(`  [ok] ${ms < 0.1 ? "<0,1" : ms.toFixed(1).replace(".", ",")} ms`, "ok");
  await wait(200);
}

/* ---------- kết quả ---------- */
for (const c of CLASSES) {
  const row = el("div", null, "bar");
  row.dataset.class = c;
  const track = el("div");
  track.append(el("i"));
  row.append(el("span", c), track, el("output", "0,0%"));
  $("bars").append(row);
}
function setBars(p) {
  document.querySelectorAll(".bar").forEach(b => {
    const v = p ? p[b.dataset.class] : 0;
    b.querySelector("i").style.transform = `scaleX(${v})`;
    b.querySelector("output").textContent = pct(v).replace(".", ",");
  });
}
function reset() {
  $("result").dataset.class = "idle";
  $("result").classList.remove("pop");
  $("v-name").textContent = "Đang quét…";
  $("v-desc").textContent = $("v-url").textContent = "";
  $("reasons").replaceChildren();
  $("why-hint").textContent = "Đang chờ kết quả…";
  setBars(null);
}
function show(r) {
  const [name, desc] = INFO[r.prediction], top = r.probabilities[r.prediction];
  $("result").dataset.class = r.prediction;
  void $("result").offsetWidth;                // khởi động lại animation
  $("result").classList.add("pop");
  $("v-name").textContent = name;
  $("v-desc").textContent = (top < 0.6 ? "Mô hình chưa chắc chắn. " : "") + desc +
    (r.shared_service ? " Lưu ý: đây là dịch vụ có thật nhưng ai cũng đăng nội dung lên được. Chuỗi URL không cho biết ai đăng, nên hãy xác nhận với người gửi trước khi mở." : "") +
    (r.bare_domain && !r.tranco_rank ? " Lưu ý: URL chỉ có tên miền nên ít dấu hiệu để phân tích, kết quả kém tin cậy hơn." : "");
  $("v-url").textContent = r.input;
  setBars(r.probabilities);
  $("why-hint").textContent =
    `Mức ảnh hưởng tới kết luận “${r.prediction}”, xếp từ mạnh tới yếu.`;
  const max = Math.max(...r.reasons.map(x => Math.abs(x.shap)), 1e-9);
  $("reasons").replaceChildren(...r.reasons.map((x, i) => {
    const li = el("li", null, x.shap > 0 ? "up" : "down");
    li.title = `${x.feature} = ${x.value.toFixed(3)}, SHAP ${x.shap.toFixed(3)}`;
    li.style.animationDelay = i * 60 + "ms";
    const bar = el("div");
    bar.style.width = Math.max(2, Math.abs(x.shap) / max * 100) + "%";
    li.append(el("span", x.text), el("em", x.shap > 0 ? "▲ ủng hộ" : "▼ phản đối"), bar);
    return li;
  }));
  $("reasons").closest("section").dataset.class = r.prediction;
}

/* ---------- lịch sử (chỉ trong phiên của tab) ---------- */
let past = [];
try { past = JSON.parse(sessionStorage.getItem("scans")) || []; } catch { /* bỏ qua */ }
function drawHistory() {
  $("hist-empty").hidden = past.length > 0;
  $("clear").hidden = past.length === 0;
  $("history").replaceChildren(...past.map(r => {
    const li = el("li"), b = el("button");
    b.type = "button";
    b.dataset.class = r.prediction;
    b.title = r.input;
    b.append(el("span", r.input),
      el("strong", `${r.prediction} ${pct(r.probabilities[r.prediction]).replace(".", ",")}`));
    b.onclick = () => { if (!busy) { $("url").value = r.input; reset(); show(r); } };
    li.append(b);
    return li;
  }));
}
function remember(r) {
  past = [r, ...past.filter(x => x.input !== r.input)].slice(0, 30);
  try { sessionStorage.setItem("scans", JSON.stringify(past)); } catch { /* bỏ qua */ }
  drawHistory();
}
$("clear").onclick = () => {
  past = [];
  try { sessionStorage.removeItem("scans"); } catch { /* bỏ qua */ }
  drawHistory();
};

/* ---------- quét ---------- */
let busy = false;
async function call(url) {
  const res = await fetch("/api/scan", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "URL không hợp lệ.");
  return data;
}
async function scan(url) {
  url = url.trim();
  if (busy) return;
  if (!url) { $("url").focus(); return; }
  busy = $("go").disabled = true;
  $("radar").classList.add("on");
  log.classList.add("busy");
  log.replaceChildren();
  reset();
  try {
    const [r] = await Promise.all([call(url), wait(350)]);
    const p = r.parts;
    await step("Chuẩn hóa chuỗi", [
      "tên miền: " + p.domain + (p.subdomain ? `  (phụ: ${p.subdomain})` : ""),
      "đường dẫn: " + (p.path || "(trống)")], r.ms.normalize);
    await step("Trích đặc trưng", [
      `${r.n_active} / ${r.n_features.toLocaleString("vi")} đặc trưng khác 0`], r.ms.features);
    await step("Chạy mô hình XGBoost", [`${r.n_trees.toLocaleString("vi")} cây quyết định`], r.ms.model);
    await step("Tra uy tín tên miền", [r.shared_service ? "dịch vụ nhiều người dùng: không tính uy tín"
      : r.tranco_rank ? `hạng ${r.tranco_rank.toLocaleString("vi")} trong Tranco top 1 triệu`
      : "không có trong Tranco top 1 triệu"]);
    await step("Giải thích bằng SHAP", [], r.ms.explain);
    say(`> Kết luận: ${r.prediction} (${pct(r.probabilities[r.prediction]).replace(".", ",")})`, "ok");
    show(r);
    remember(r);
  } catch (e) {
    const msg = e instanceof TypeError ? "Không kết nối được máy chủ. Kiểm tra run_demo.py còn chạy không." : e.message;
    say("! " + msg, "er");
    $("v-name").textContent = "Không quét được";
    $("v-desc").textContent = msg;
    $("why-hint").textContent = "Chưa có kết quả để giải thích.";
  } finally {
    busy = $("go").disabled = false;
    $("radar").classList.remove("on");
    log.classList.remove("busy");
  }
}
$("form").onsubmit = e => { e.preventDefault(); scan($("url").value); };
for (const [name, url] of SAMPLES) {
  const b = el("button", name);
  b.type = "button";
  b.title = url;
  b.onclick = () => { if (!busy) { $("url").value = url; scan(url); } };
  $("samples").append(b);
}
drawHistory();
say("Sẵn sàng.", "ok");
fetch("/api/health").then(r => r.json()).then(h => {
  $("led").className = "on";
  $("status").textContent = `mô hình sẵn sàng, ${h.features.toLocaleString("vi")} đặc trưng`;
}).catch(() => { $("led").className = "off"; $("status").textContent = "mất kết nối máy chủ"; });

/* ---------- mưa ký tự ---------- */
if (!calm) {
  const cv = $("rain"), g = cv.getContext("2d"), S = 16;
  const glyphs = "01アカサタナハマヤラワ:/.?=&%#@<>";
  let drops = [];
  const size = () => {
    cv.width = innerWidth;
    cv.height = innerHeight;
    drops = Array.from({ length: Math.ceil(cv.width / S) }, (_, i) =>
      drops[i] ?? Math.random() * -cv.height / S);
    g.font = S - 2 + "px monospace";
  };
  addEventListener("resize", size);
  size();
  let last = 0;
  requestAnimationFrame(function draw(t) {
    requestAnimationFrame(draw);
    if (t - last < 60) return;                 // ~16 khung/giây là đủ, nhẹ CPU
    last = t;
    g.fillStyle = "rgba(4,9,11,.12)";
    g.fillRect(0, 0, cv.width, cv.height);
    drops.forEach((y, i) => {
      g.fillStyle = i % 5 ? "#2bff9a" : "#25e0ff";
      g.fillText(glyphs[Math.random() * glyphs.length | 0], i * S, y * S);
      drops[i] = y * S > cv.height && Math.random() > .975 ? 0 : y + 1;
    });
  });
}
