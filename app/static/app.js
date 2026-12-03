/* Halaman demo sentimen. Tanpa framework: satu berkas, tanpa build step.
   Kontrak API: POST /predict (x-api-key), POST /predict/batch?format=json|csv. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    config: null,
    key: "",
    lastFile: null,
    lastPrediction: null,
    detected: null,
  };

  const EXAMPLES = [
    {
      label: "Negatif",
      title: "One Star",
      text: "The game crashes every 20 minutes on my PC. The story is a rehash of the first one, the combat feels clunky, and the microtransactions are everywhere. Refunded after two hours and I regret even that.",
    },
    {
      label: "Positif",
      title: "One of the best games I've played",
      text: "I have poured over 120 hours into this and it still surprises me. The world design is stunning, the soundtrack is gorgeous, and the side quests actually have weight. Worth every rupiah.",
    },
  ];

  /* ------------------------------------------------------------- helpers */

  const fmt = new Intl.NumberFormat("id-ID");

  const pct = (value) => `${(value * 100).toFixed(1).replace(".", ",")}%`;

  function showBanner(title, text) {
    $("banner-title").textContent = title;
    $("banner-text").textContent = text;
    $("banner").hidden = false;
  }

  function hideBanner() {
    $("banner").hidden = true;
  }

  function setBusy(button, busy) {
    button.classList.toggle("is-busy", busy);
    button.disabled = busy;
  }

  async function errorOf(response) {
    let detail = `Permintaan gagal (HTTP ${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail) && body.detail.length) {
        detail = body.detail.map((item) => item.msg || "input tidak valid").join("; ");
      }
    } catch {
      /* respons bukan JSON: pakai pesan default */
    }
    return { detail, status: response.status };
  }

  function handleFailure(error, context) {
    if (error.status === 401) {
      showBanner(
        "Kunci API ditolak",
        `${error.detail} Isi kembali kolom kunci di bagian bawah formulir — inilah respons yang diharapkan ketika header x-api-key kosong.`
      );
      $("key-state").textContent = "kosong";
      $("key-state").classList.add("is-missing");
      const drawer = document.querySelector(".key");
      if (drawer) drawer.open = true;
      $("api-key").focus();
      return;
    }
    showBanner(context, error.detail);
  }

  /* ---------------------------------------------------------------- boot */

  async function boot() {
    try {
      const response = await fetch("/ui/config");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      state.config = await response.json();
    } catch {
      showBanner(
        "Konfigurasi tidak terbaca",
        "Halaman tidak bisa memuat konfigurasi layanan. Muat ulang halaman ini."
      );
      return;
    }

    const config = state.config;
    const version = String(config.model_version);
    $("meta-model").textContent = `${config.model_name} ${version.startsWith("v") ? version : `v${version}`}`;
    $("meta-threshold").textContent = config.threshold.toFixed(2).replace(".", ",");
    $("meta-f1").textContent = config.validation_macro_f1
      ? config.validation_macro_f1.toFixed(4).replace(".", ",")
      : "—";
    $("cap-rows").textContent = fmt.format(config.max_batch_rows);

    state.key = config.api_key || "";
    if (config.api_key) {
      // Demo kelas: server mengirim kuncinya agar header dan 401 bisa
      // diperagakan langsung saat kunci dikosongkan.
      $("api-key").value = config.api_key;
      $("key-state").textContent = "terisi";
    } else {
      // Server publik: kunci tidak dibagikan lewat halaman. Drawer sengaja
      // dibiarkan tertutup supaya formulir tetap utuh di layar; drawer dibuka
      // otomatis oleh handleFailure saat prediksi pertama gagal 401.
      $("api-key").value = "";
      $("key-state").textContent = "perlu diisi";
      $("key-state").classList.add("is-missing");
    }
  }

  /* ------------------------------------------------------- satu ulasan */

  function renderResult(body) {
    const isPos = body.label === "positif";
    const panel = $("verdict");
    $("verdict-empty").hidden = true;
    $("verdict-result").hidden = false;

    const label = $("verdict-label");
    label.textContent = body.label;
    label.className = `verdict__label ${isPos ? "is-pos" : "is-neg"}`;

    $("verdict-sub").textContent = isPos
      ? `P(positif) ${pct(body.score)} — di atas ambang ${body.threshold.toFixed(2).replace(".", ",")}`
      : `P(positif) ${pct(body.score)} — di bawah ambang ${body.threshold.toFixed(2).replace(".", ",")}`;

    const clamped = Math.min(100, Math.max(0, body.score * 100));
    const fill = $("scale-fill");
    fill.style.width = `${clamped}%`;
    fill.classList.toggle("is-neg", !isPos);

    $("scale-marker").style.left = `${clamped}%`;

    const thresholdPct = Math.min(100, Math.max(0, body.threshold * 100));
    $("scale-threshold").style.left = `${thresholdPct}%`;
    $("scale-threshold-label").textContent = body.threshold.toFixed(2).replace(".", ",");

    $("r-score").textContent = body.score.toFixed(4).replace(".", ",");
    $("r-threshold").textContent = body.threshold.toFixed(2).replace(".", ",");
    $("r-latency").textContent =
      typeof body.latency_ms === "number" ? `${body.latency_ms.toFixed(1).replace(".", ",")} ms` : "—";
    $("r-json").textContent = JSON.stringify(body, null, 2);

    const warning = $("r-warning");
    if (body.warning) {
      warning.textContent = body.warning;
      warning.hidden = false;
    } else {
      warning.hidden = true;
    }

    panel.dataset.state = body.label;
  }

  function syncCount() {
    const field = $("teks");
    $("teks-count").textContent = fmt.format(field.value.length);
  }

  async function submitOne(event) {
    event.preventDefault();
    hideBanner();
    syncCount();

    const text = $("teks").value.trim();
    if (!text) {
      showBanner("Isi ulasan belum diisi", "Kolom teks wajib berisi minimal satu karakter.");
      $("teks").focus();
      return;
    }

    const button = $("btn-predict");
    setBusy(button, true);

    const key = $("api-key").value.trim();
    state.key = key;
    $("key-state").textContent = key ? "terisi" : "kosong";
    $("key-state").classList.toggle("is-missing", !key);

    const title = $("judul").value.trim();
    const payload = title ? { text, title } : { text };

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-api-key": key },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        handleFailure(await errorOf(response), "Prediksi gagal");
        return;
      }

      renderResult(await response.json());
    } catch {
      showBanner("Tidak bisa menghubungi layanan", "Periksa koneksi lalu coba lagi.");
    } finally {
      setBusy(button, false);
    }
  }

  /* ------------------------------------------------------------- berkas */

  function fillColumns(detected, columns) {
    const textSelect = $("kolom-teks");
    const titleSelect = $("kolom-judul");

    textSelect.innerHTML = "";
    columns.forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      option.selected = name === detected.suggested_text;
      textSelect.append(option);
    });

    titleSelect.innerHTML = "";
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "— tanpa judul —";
    titleSelect.append(none);
    columns.forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      option.selected = name === detected.suggested_title;
      titleSelect.append(option);
    });

    const guessed = detected.suggested_text
      ? `Kolom teks terdeteksi: <strong>${escapeHtml(detected.suggested_text)}</strong>. Ganti bila salah.`
      : "";

    $("mapping-note").innerHTML = `${guessed} ${fmt.format(detected.rows)} baris • format ${detected.format.toUpperCase()}.`;
    $("mapping").hidden = false;
    $("batch-actions").hidden = false;
  }

  function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = value;
    return div.innerHTML;
  }

  async function inspectFile(file) {
    hideBanner();
    state.lastFile = file;
    state.lastPrediction = null;
    $("file-name").hidden = false;
    $("file-name").textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
    $("btn-download").disabled = true;
    $("batch-summary").hidden = true;
    $("table-wrap").hidden = true;

    const body = new FormData();
    body.append("file", file);

    try {
      const response = await fetch("/batch/columns", {
        method: "POST",
        headers: { "x-api-key": state.key || $("api-key").value.trim() },
        body,
      });

      if (!response.ok) {
        handleFailure(await errorOf(response), "Berkas tidak bisa dibaca");
        $("mapping").hidden = true;
        $("batch-actions").hidden = true;
        return;
      }

      state.detected = await response.json();
      fillColumns(state.detected, state.detected.columns);
    } catch {
      showBanner("Tidak bisa menghubungi layanan", "Periksa koneksi lalu coba lagi.");
    }
  }

  async function runBatch() {
    if (!state.lastFile) return;
    hideBanner();

    const button = $("btn-batch");
    setBusy(button, true);

    const body = new FormData();
    body.append("file", state.lastFile);

    const params = new URLSearchParams({ format: "json" });
    const chosenText = $("kolom-teks").value;
    const chosenTitle = $("kolom-judul").value;
    if (chosenText) params.set("text_column", chosenText);
    if (chosenTitle) params.set("title_column", chosenTitle);

    try {
      const response = await fetch(`/predict/batch?${params}`, {
        method: "POST",
        headers: { "x-api-key": state.key || $("api-key").value.trim() },
        body,
      });

      if (!response.ok) {
        handleFailure(await errorOf(response), "Prediksi berkas gagal");
        return;
      }

      const result = await response.json();
      state.lastPrediction = result;
      renderBatch(result);
      $("btn-download").disabled = false;
    } catch {
      showBanner("Tidak bisa menghubungi layanan", "Periksa koneksi lalu coba lagi.");
    } finally {
      setBusy(button, false);
    }
  }

  function renderBatch(result) {
    const summary = result.summary;
    $("t-rows").textContent = fmt.format(summary.rows);
    $("t-pos").textContent = fmt.format(summary.positif);
    $("t-neg").textContent = fmt.format(summary.negatif);
    $("t-mean").textContent = summary.mean_score.toFixed(3).replace(".", ",");

    $("batch-note").textContent =
      `Kolom teks: ${summary.text_column}` +
      (summary.title_column ? ` · kolom judul: ${summary.title_column}` : " · tanpa judul") +
      ` · ${result.latency_ms.toFixed(0)} ms untuk ${fmt.format(summary.rows)} baris.`;

    const notice = $("t-warning");
    if (summary.unknown > 0) {
      notice.textContent =
        `${fmt.format(summary.unknown)} dari ${fmt.format(summary.rows)} baris tidak memuat satu kata pun ` +
        "yang dikenali model. Model dilatih hanya pada ulasan berbahasa Inggris, jadi baris tersebut " +
        "diberi label dari proporsi kelas saat training, bukan dari isi ulasannya. " +
        "Kolom 'unknown' pada CSV menandai baris mana saja.";
      notice.hidden = false;
    } else {
      notice.hidden = true;
    }

    const tbody = $("preview-body");
    tbody.innerHTML = "";
    for (const row of result.preview) {
      const tr = document.createElement("tr");
      const isPos = row.label === "positif";
      tr.innerHTML = `
        <td class="col-num">${row.row}</td>
        <td>${escapeHtml(row.text)}</td>
        <td><span class="pill ${isPos ? "is-pos" : "is-neg"}">${row.label}</span></td>
        <td class="col-num">${row.score.toFixed(3).replace(".", ",")}</td>`;
      tbody.append(tr);
    }

    $("preview-foot").textContent =
      `Menampilkan ${result.preview.length} dari ${fmt.format(summary.rows)} baris. ` +
      "Unduh CSV untuk hasil lengkap dengan kolom label dan score.";

    $("batch-summary").hidden = false;
    $("table-wrap").hidden = false;
  }

  async function downloadCsv() {
    if (!state.lastFile) return;
    hideBanner();

    const button = $("btn-download");
    setBusy(button, true);

    const body = new FormData();
    body.append("file", state.lastFile);

    const params = new URLSearchParams({ format: "csv" });
    const chosenText = $("kolom-teks").value;
    const chosenTitle = $("kolom-judul").value;
    if (chosenText) params.set("text_column", chosenText);
    if (chosenTitle) params.set("title_column", chosenTitle);

    try {
      const response = await fetch(`/predict/batch?${params}`, {
        method: "POST",
        headers: { "x-api-key": state.key || $("api-key").value.trim() },
        body,
      });

      if (!response.ok) {
        handleFailure(await errorOf(response), "Unduhan gagal");
        return;
      }

      const blob = await response.blob();
      const disposition = response.headers.get("Content-Disposition") || "";
      const match = disposition.match(/filename="?([^"]+)"?/);
      const filename = match ? match[1] : "prediksi.csv";

      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.append(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch {
      showBanner("Unduhan gagal", "Tidak bisa mengambil berkas hasil.");
    } finally {
      setBusy(button, false);
    }
  }

  /* ---------------------------------------------------------------- tabs */

  function switchTab(active) {
    const single = active === "tab-satu";
    $("tab-satu").classList.toggle("is-active", single);
    $("tab-berkas").classList.toggle("is-active", !single);
    $("tab-satu").setAttribute("aria-selected", String(single));
    $("tab-berkas").setAttribute("aria-selected", String(!single));
    $("panel-satu").hidden = !single;
    $("panel-berkas").hidden = single;
  }

  /* ---------------------------------------------------------------- wire */

  document.addEventListener("DOMContentLoaded", () => {
    boot();

    $("form-satu").addEventListener("submit", submitOne);

    $("teks").addEventListener("input", (event) => {
      $("teks-count").textContent = fmt.format(event.target.value.length);
    });

    let exampleIndex = 0;
    $("btn-contoh").addEventListener("click", () => {
      const example = EXAMPLES[exampleIndex % EXAMPLES.length];
      exampleIndex += 1;
      $("judul").value = example.title;
      $("teks").value = example.text;
      syncCount();
      $("teks").focus();
    });

    $("banner-close").addEventListener("click", hideBanner);

    $("tab-satu").addEventListener("click", () => switchTab("tab-satu"));
    $("tab-berkas").addEventListener("click", () => switchTab("tab-berkas"));

    const drop = $("drop");
    const input = $("file");

    $("btn-browse").addEventListener("click", () => input.click());

    input.addEventListener("change", () => {
      if (input.files && input.files[0]) inspectFile(input.files[0]);
    });

    ["dragenter", "dragover"].forEach((type) => {
      drop.addEventListener(type, (event) => {
        event.preventDefault();
        drop.classList.add("is-over");
      });
    });

    ["dragleave", "drop"].forEach((type) => {
      drop.addEventListener(type, (event) => {
        event.preventDefault();
        drop.classList.remove("is-over");
      });
    });

    drop.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (file) inspectFile(file);
    });

    $("btn-batch").addEventListener("click", runBatch);
    $("btn-download").addEventListener("click", downloadCsv);
  });
})();
