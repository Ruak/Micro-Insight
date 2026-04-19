(function () {
  var segments = [
    {
      t: 12,
      pct: 20,
      verdict: "证据不足 · 建议复核",
      conf: "0.42",
      mol: [0.15, 0.22, 0.38, 0.18, 0.07],
      caption: "MOL：若干类别概率（模拟）",
      patterns: ["上庭紧张线索", "未匹配微笑协同"],
    },
    {
      t: 28,
      pct: 47,
      verdict: "言语积极 vs 非言语紧张 · 不一致线索",
      conf: "0.61",
      mol: [0.12, 0.18, 0.45, 0.15, 0.1],
      caption: "MOL：峰值偏移（模拟）",
      patterns: ["AU12 峰值", "AU6 未协同"],
    },
    {
      t: 45,
      pct: 75,
      verdict: "风险提示 · 建议人工面谈",
      conf: "0.74",
      mol: [0.08, 0.1, 0.52, 0.22, 0.08],
      caption: "MOL：高不确定区间（模拟）",
      patterns: ["多 AU 短时切换", "建议复核"],
    },
  ];

  var evidence = [
    {
      seg: 0,
      type: "expression",
      time: "00:10–00:14",
      text: "AU1+AU4 短时共现（模拟）：对应 FACS 上庭收紧的肌肉描述，仅供复核，不等同情绪标签（参见知识库 §1）。",
    },
    {
      seg: 1,
      type: "expression",
      time: "00:26–00:30",
      text: "AU12 升高而 AU6 未协同（模拟）：或提示非 Duchenne 式笑型线索，需结合视频质量与基线（产品定位为线索，非测谎）。",
    },
    {
      seg: 2,
      type: "context",
      time: "（用户输入）",
      text: "自陈「已经好多了」与上述肌肉线索并存 → 生成「一致性 / 不一致性」提示供持照专业人员参考，禁止自动抑郁康复结论（知识库 §3）。",
    },
    {
      seg: 1,
      type: "knowledge",
      time: "知识库",
      text: "Levine（2018）强调由表情逆推欺骗的高假阳性风险；系统应并列展示文本情境与人工复核入口。",
    },
  ];

  var activeSeg = 0;
  var activeTab = "mol";

  function el(id) {
    return document.getElementById(id);
  }

  var timelineProgress = el("timelineProgress");
  var timelineBar = el("timelineBar");
  var fakeVideoLabel = el("fakeVideoLabel");
  var verdictText = el("verdictText");
  var confText = el("confText");
  var chartCaption = el("chartCaption");
  var keyframesEl = el("keyframes");
  var evidenceList = el("evidenceList");
  var chartArea = el("chartArea");
  var reviewAck = el("reviewAck");
  var exportBtn = el("exportBtn");
  var timeReadout = el("timeReadout");
  var patternStrip = el("patternStrip");

  if (!timelineBar || !chartArea) return;

  function formatTime(sec) {
    var m = Math.floor(sec / 60);
    var s = sec % 60;
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  }

  function renderPatterns(patterns) {
    if (!patternStrip) return;
    patternStrip.innerHTML = "";
    patterns.forEach(function (p, i) {
      var span = document.createElement("span");
      span.className = "chip" + (i === 0 ? " chip--hit" : "");
      span.textContent = p;
      patternStrip.appendChild(span);
    });
  }

  function drawChart(values, labels) {
    labels = labels || ["类A", "类B", "类C", "类D", "类E"];
    var w = 560;
    var h = 220;
    var pad = 28;
    var max = Math.max.apply(null, values.concat([0.01]));
    var n = values.length;
    var barW = (w - pad * 2) / n - 10;
    var rects = "";
    values.forEach(function (v, i) {
      var bh = (v / max) * (h - pad - 20);
      var x = pad + i * (barW + 10);
      var y = h - pad - bh;
      rects +=
        '<rect x="' +
        x +
        '" y="' +
        y +
        '" width="' +
        barW +
        '" height="' +
        bh +
        '" rx="5" fill="#111111"/>';
    });
    var txts = "";
    labels.forEach(function (lab, i) {
      var x = pad + i * (barW + 10) + barW / 2;
      txts +=
        '<text x="' +
        x +
        '" y="' +
        (h - 8) +
        '" text-anchor="middle" fill="#78716c" font-size="11" font-family="DM Sans, system-ui, sans-serif">' +
        lab +
        "</text>";
    });
    chartArea.innerHTML =
      '<svg viewBox="0 0 ' +
      w +
      " " +
      h +
      '" preserveAspectRatio="xMidYMid meet" role="img" aria-label="模拟信号图">' +
      rects +
      txts +
      "</svg>";
  }

  function applyTabChart() {
    var s = segments[activeSeg];
    if (activeTab === "mol") {
      chartCaption.textContent = s.caption;
      drawChart(s.mol);
    } else if (activeTab === "au") {
      chartCaption.textContent = "AU：AU4 / AU12 / AU6 强度（模拟，帧聚合）";
      drawChart([0.35, 0.62, 0.28], ["AU4", "AU12", "AU6"]);
    } else {
      chartCaption.textContent = "融合：MOL 与 AU 加权聚合（模拟）";
      drawChart(
        s.mol.map(function (v, i) {
          return v * (i === 2 ? 1.2 : 0.9);
        })
      );
    }
  }

  function setSegment(i) {
    activeSeg = Math.max(0, Math.min(i, segments.length - 1));
    var s = segments[activeSeg];
    timelineProgress.style.width = s.pct + "%";
    timelineBar.setAttribute("aria-valuenow", String(Math.round(s.pct)));
    fakeVideoLabel.textContent = "模拟画面 · " + formatTime(s.t);
    if (timeReadout) timeReadout.textContent = formatTime(s.t);
    verdictText.textContent = s.verdict;
    confText.textContent = "置信 " + s.conf;
    renderPatterns(s.patterns);
    applyTabChart();

    document.querySelectorAll(".kf").forEach(function (k, idx) {
      k.classList.toggle("active", idx === activeSeg);
    });
    document.querySelectorAll(".evidence-list li").forEach(function (li) {
      li.classList.toggle("active", parseInt(li.dataset.seg, 10) === activeSeg);
    });
  }

  segments.forEach(function (_, i) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "kf" + (i === 0 ? " active" : "");
    b.textContent = "KF" + (i + 1);
    b.addEventListener("click", function () {
      setSegment(i);
    });
    keyframesEl.appendChild(b);
  });

  evidence.forEach(function (ev) {
    var li = document.createElement("li");
    li.dataset.seg = String(ev.seg);
    li.innerHTML =
      '<div class="ev-head"><span class="ev-type">' +
      ev.type +
      '</span><span class="ev-time">' +
      ev.time +
      "</span></div>" +
      ev.text;
    li.addEventListener("click", function () {
      setSegment(ev.seg);
    });
    if (ev.seg === 0) li.classList.add("active");
    evidenceList.appendChild(li);
  });

  timelineBar.addEventListener("click", function (e) {
    var rect = timelineBar.getBoundingClientRect();
    var x = e.clientX - rect.left;
    var pct = x / rect.width;
    var nearest = 0;
    var best = 1;
    segments.forEach(function (s, i) {
      var d = Math.abs(s.pct / 100 - pct);
      if (d < best) {
        best = d;
        nearest = i;
      }
    });
    setSegment(nearest);
  });

  document.querySelectorAll(".tab").forEach(function (tab) {
    tab.addEventListener("click", function () {
      document.querySelectorAll(".tab").forEach(function (t) {
        var on = t === tab;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", on ? "true" : "false");
      });
      activeTab = tab.dataset.tab;
      applyTabChart();
    });
  });

  if (reviewAck && exportBtn) {
    reviewAck.addEventListener("change", function () {
      exportBtn.disabled = !reviewAck.checked;
      exportBtn.style.opacity = reviewAck.checked ? "1" : "0.5";
    });
    exportBtn.addEventListener("click", function () {
      alert("原型：此处可接 PDF/JSON 导出。");
    });
  }

  setSegment(0);
})();
