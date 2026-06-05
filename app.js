const FEATURES = [
  "male",
  "age",
  "currentSmoker",
  "cigsPerDay",
  "BPMeds",
  "prevalentStroke",
  "prevalentHyp",
  "diabetes",
  "totChol",
  "sysBP",
  "diaBP",
  "BMI",
  "glucose",
];

const state = {
  medians: {},
  smokerMedianCigs: 0,
  means: {},
  stds: {},
  weights: [],
  bias: 0,
  metrics: null,
  rows: [],
};

const $ = (id) => document.getElementById(id);

function toNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function median(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

function prepareRows() {
  const rawRows = window.FRAMINGHAM_ROWS || [];
  state.rows = rawRows
    .map((row) => {
      const parsed = {};
      [...FEATURES, "TenYearCHD"].forEach((key) => {
        parsed[key] = toNumber(row[key]);
      });
      return parsed;
    })
    .filter((row) => row.TenYearCHD === 0 || row.TenYearCHD === 1);

  FEATURES.forEach((feature) => {
    state.medians[feature] = median(state.rows.map((row) => row[feature]));
  });
  state.smokerMedianCigs = median(
    state.rows
      .filter((row) => row.currentSmoker === 1)
      .map((row) => row.cigsPerDay)
  );

  state.rows.forEach((row) => {
    FEATURES.forEach((feature) => {
      if (!Number.isFinite(row[feature])) row[feature] = state.medians[feature];
    });
  });
}

function standardizeRows(rows) {
  FEATURES.forEach((feature) => {
    const values = rows.map((row) => row[feature]);
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
    state.means[feature] = mean;
    state.stds[feature] = Math.sqrt(variance) || 1;
  });
}

function vectorize(row) {
  return FEATURES.map((feature) => (row[feature] - state.means[feature]) / state.stds[feature]);
}

function trainModel() {
  prepareRows();
  const trainSize = Math.floor(state.rows.length * 0.8);
  const train = state.rows.slice(0, trainSize);
  const test = state.rows.slice(trainSize);

  standardizeRows(train);
  state.weights = FEATURES.map(() => 0);
  state.bias = 0;

  const learningRate = 0.08;
  const l2 = 0.002;

  for (let epoch = 0; epoch < 900; epoch += 1) {
    const gradients = FEATURES.map(() => 0);
    let biasGradient = 0;

    train.forEach((row) => {
      const x = vectorize(row);
      const score = state.bias + x.reduce((sum, value, index) => sum + value * state.weights[index], 0);
      const error = sigmoid(score) - row.TenYearCHD;
      x.forEach((value, index) => {
        gradients[index] += error * value;
      });
      biasGradient += error;
    });

    state.weights = state.weights.map((weight, index) => {
      const gradient = gradients[index] / train.length + l2 * weight;
      return weight - learningRate * gradient;
    });
    state.bias -= learningRate * (biasGradient / train.length);
  }

  state.metrics = evaluate(test);
}

function predictProbability(row) {
  const fullRow = { ...row };
  FEATURES.forEach((feature) => {
    if (!Number.isFinite(fullRow[feature])) fullRow[feature] = state.medians[feature];
  });
  const x = vectorize(fullRow);
  const score = state.bias + x.reduce((sum, value, index) => sum + value * state.weights[index], 0);
  return sigmoid(score);
}

function evaluate(rows) {
  let correct = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;

  rows.forEach((row) => {
    const prediction = predictProbability(row) >= 0.2 ? 1 : 0;
    if (prediction === row.TenYearCHD) correct += 1;
    if (prediction === 1 && row.TenYearCHD === 1) tp += 1;
    if (prediction === 1 && row.TenYearCHD === 0) fp += 1;
    if (prediction === 0 && row.TenYearCHD === 1) fn += 1;
  });

  return {
    accuracy: correct / rows.length,
    precision: tp / (tp + fp || 1),
    recall: tp / (tp + fn || 1),
    samples: rows.length,
  };
}

function calculateBMI() {
  const heightM = toNumber($("height").value) / 100;
  const weight = toNumber($("weight").value);
  if (!heightM || !weight) return state.medians.BMI;
  return weight / (heightM * heightM);
}

function bmiCategory(bmi) {
  if (bmi < 18.5) return "저체중";
  if (bmi < 23) return "정상";
  if (bmi < 25) return "과체중";
  if (bmi < 30) return "비만";
  return "고도비만";
}

function formRow() {
  const bmi = calculateBMI();
  const totCholUnknown = $("totCholUnknown").checked;
  const glucoseUnknown = $("glucoseUnknown").checked;
  const sysBPUnknown = $("sysBPUnknown").checked;
  const diaBPUnknown = $("diaBPUnknown").checked;
  const currentSmoker = Number($("currentSmoker").value);
  const cigs = currentSmoker ? toNumber($("cigsPerDay").value) : 0;

  return {
    row: {
      male: Number($("male").value),
      age: toNumber($("age").value),
      currentSmoker,
      cigsPerDay: cigs || (currentSmoker ? state.smokerMedianCigs : 0),
      BPMeds: $("BPMeds").checked ? 1 : 0,
      prevalentStroke: $("prevalentStroke").checked ? 1 : 0,
      prevalentHyp: $("prevalentHyp").checked ? 1 : 0,
      diabetes: $("diabetes").checked ? 1 : 0,
      totChol: totCholUnknown ? state.medians.totChol : toNumber($("totChol").value),
      sysBP: sysBPUnknown ? state.medians.sysBP : toNumber($("sysBP").value),
      diaBP: diaBPUnknown ? state.medians.diaBP : toNumber($("diaBP").value),
      BMI: bmi,
      glucose: glucoseUnknown ? state.medians.glucose : toNumber($("glucose").value),
    },
    replacements: {
      totChol: totCholUnknown,
      glucose: glucoseUnknown,
      sysBP: sysBPUnknown,
      diaBP: diaBPUnknown,
      cigsPerDay: currentSmoker && !toNumber($("cigsPerDay").value),
    },
  };
}

function riskLevel(probability) {
  if (probability < 0.2) return { text: "낮음", className: "low" };
  if (probability < 0.5) return { text: "보통", className: "medium" };
  if (probability < 0.8) return { text: "주의", className: "caution" };
  return { text: "높음", className: "high" };
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function renderPrediction(event) {
  if (event) event.preventDefault();
  const { row, replacements } = formRow();
  const probability = predictProbability(row);
  const level = riskLevel(probability);

  const nonSmokerRow = { ...row, currentSmoker: 0, cigsPerDay: 0 };
  const smokerRow = {
    ...row,
    currentSmoker: 1,
    cigsPerDay: row.cigsPerDay > 0 ? row.cigsPerDay : state.smokerMedianCigs,
  };
  const nonSmokerProb = predictProbability(nonSmokerRow);
  const smokerProb = predictProbability(smokerRow);

  $("probability").textContent = formatPercent(probability);
  $("probability").className = `probability ${level.className}`;
  $("resultLabel").className = `result-label ${level.className}`;
  $("riskBadge").textContent = level.text;
  $("riskBadge").className = `risk-badge ${level.className}`;
  $("interpretation").textContent =
    `입력한 생체 지표를 기준으로 10년 내 심혈관 질환 위험도가 '${level.text}' 단계로 예측되었습니다. 이 값은 의학적 진단이 아니라 데이터 기반 시뮬레이션입니다.`;
  $("nonSmokerProb").textContent = formatPercent(nonSmokerProb);
  $("smokerProb").textContent = formatPercent(smokerProb);
  $("riskGap").textContent = `${smokerProb >= nonSmokerProb ? "+" : ""}${formatPercent(smokerProb - nonSmokerProb)}`;

  const used = [];
  if (replacements.totChol) used.push(`총 콜레스테롤: 중앙값 ${state.medians.totChol.toFixed(0)} mg/dL`);
  if (replacements.glucose) used.push(`혈당: 중앙값 ${state.medians.glucose.toFixed(0)} mg/dL`);
  if (replacements.sysBP) used.push(`수축기 혈압: 중앙값 ${state.medians.sysBP.toFixed(0)} mmHg`);
  if (replacements.diaBP) used.push(`이완기 혈압: 중앙값 ${state.medians.diaBP.toFixed(0)} mmHg`);
  if (replacements.cigsPerDay) used.push(`하루 흡연량: 흡연자 기준 대체값 ${state.smokerMedianCigs.toFixed(0)}개비`);
  used.push(`BMI: 키와 몸무게로 계산한 값 ${row.BMI.toFixed(1)}`);
  $("usedValues").innerHTML = used.map((item) => `<div>${item}</div>`).join("");
}

function renderMetrics() {
  $("metrics").innerHTML = `
    <div><dt>정확도</dt><dd>${formatPercent(state.metrics.accuracy)}</dd></div>
    <div><dt>정밀도</dt><dd>${formatPercent(state.metrics.precision)}</dd></div>
    <div><dt>재현율</dt><dd>${formatPercent(state.metrics.recall)}</dd></div>
    <div><dt>검증 데이터</dt><dd>${state.metrics.samples}개</dd></div>
  `;
}

function renderSmokingChart() {
  const canvas = $("smokingChart");
  const ctx = canvas.getContext("2d");
  const groups = [0, 1].map((smoker) => {
    const rows = state.rows.filter((row) => row.currentSmoker === smoker);
    return rows.reduce((sum, row) => sum + row.TenYearCHD, 0) / rows.length;
  });
  const labels = ["비흡연", "흡연"];
  const colors = ["#0f766e", "#b45309"];
  const max = Math.max(...groups) * 1.25;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "14px Arial";
  ctx.fillStyle = "#607078";
  ctx.fillText("10년 내 질환 발생 비율", 32, 30);

  groups.forEach((value, index) => {
    const barHeight = (value / max) * 170;
    const x = 110 + index * 180;
    const y = 240 - barHeight;
    ctx.fillStyle = colors[index];
    ctx.fillRect(x, y, 90, barHeight);
    ctx.fillStyle = "#1f2a2e";
    ctx.font = "700 16px Arial";
    ctx.fillText(formatPercent(value), x + 16, y - 12);
    ctx.font = "14px Arial";
    ctx.fillText(labels[index], x + 23, 268);
  });

  ctx.strokeStyle = "#d8e0df";
  ctx.beginPath();
  ctx.moveTo(60, 240);
  ctx.lineTo(450, 240);
  ctx.stroke();
}

function correlation(rows, keyA, keyB) {
  const values = rows
    .map((row) => [row[keyA], row[keyB]])
    .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
  const meanA = values.reduce((sum, [a]) => sum + a, 0) / values.length;
  const meanB = values.reduce((sum, [, b]) => sum + b, 0) / values.length;
  let numerator = 0;
  let denomA = 0;
  let denomB = 0;

  values.forEach(([a, b]) => {
    const da = a - meanA;
    const db = b - meanB;
    numerator += da * db;
    denomA += da * da;
    denomB += db * db;
  });

  return numerator / Math.sqrt(denomA * denomB || 1);
}

function heatColor(value) {
  const intensity = Math.min(1, Math.abs(value));
  if (value >= 0) {
    const red = Math.round(245 - intensity * 155);
    const green = Math.round(248 - intensity * 120);
    const blue = Math.round(247 - intensity * 125);
    return `rgb(${red}, ${green}, ${blue})`;
  }
  const red = Math.round(245 - intensity * 55);
  const green = Math.round(248 - intensity * 112);
  const blue = Math.round(247 - intensity * 180);
  return `rgb(${red}, ${green}, ${blue})`;
}

function renderHeatmapChart() {
  const canvas = $("heatmapChart");
  const ctx = canvas.getContext("2d");
  const items = [
    ["age", "나이"],
    ["currentSmoker", "흡연"],
    ["cigsPerDay", "흡연량"],
    ["sysBP", "수축기"],
    ["diaBP", "이완기"],
    ["totChol", "콜레스테롤"],
    ["BMI", "BMI"],
    ["glucose", "혈당"],
    ["TenYearCHD", "질환"],
  ];
  const size = 38;
  const left = 110;
  const top = 58;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#607078";
  ctx.font = "14px Arial";
  ctx.fillText("1에 가까울수록 양의 상관, -1에 가까울수록 음의 상관", 24, 28);

  items.forEach(([, label], index) => {
    ctx.fillStyle = "#38484f";
    ctx.font = "12px Arial";
    ctx.fillText(label, 24, top + index * size + 24);

    ctx.save();
    ctx.translate(left + index * size + 22, 48);
    ctx.rotate(-Math.PI / 5);
    ctx.fillText(label, 0, 0);
    ctx.restore();
  });

  items.forEach(([keyA], rowIndex) => {
    items.forEach(([keyB], colIndex) => {
      const value = correlation(state.rows, keyA, keyB);
      const x = left + colIndex * size;
      const y = top + rowIndex * size;
      ctx.fillStyle = heatColor(value);
      ctx.fillRect(x, y, size - 2, size - 2);
      ctx.fillStyle = Math.abs(value) > 0.55 ? "#ffffff" : "#1f2a2e";
      ctx.font = "10px Arial";
      ctx.fillText(value.toFixed(1), x + 8, y + 23);
    });
  });
}

function syncUnknown(inputId, checkboxId) {
  const input = $(inputId);
  const checkbox = $(checkboxId);
  input.disabled = checkbox.checked;
  checkbox.addEventListener("change", () => {
    input.disabled = checkbox.checked;
    renderPrediction();
  });
}

function updateBMI() {
  const bmi = calculateBMI();
  $("bmiPreview").textContent = bmi.toFixed(1);
  $("bmiCategory").textContent = bmiCategory(bmi);
}

function init() {
  trainModel();
  $("modelStatus").textContent = `모델 학습 완료 · 데이터 ${state.rows.length}개`;
  renderMetrics();
  renderSmokingChart();
  renderHeatmapChart();
  renderPrediction();

  $("riskForm").addEventListener("submit", renderPrediction);
  ["height", "weight"].forEach((id) => $(id).addEventListener("input", () => {
    updateBMI();
    renderPrediction();
  }));
  ["male", "age", "currentSmoker", "cigsPerDay", "totChol", "glucose", "sysBP", "diaBP"].forEach((id) => {
    $(id).addEventListener("input", renderPrediction);
    $(id).addEventListener("change", renderPrediction);
  });
  ["BPMeds", "prevalentHyp", "diabetes", "prevalentStroke"].forEach((id) => {
    $(id).addEventListener("change", renderPrediction);
  });
  syncUnknown("totChol", "totCholUnknown");
  syncUnknown("glucose", "glucoseUnknown");
  syncUnknown("sysBP", "sysBPUnknown");
  syncUnknown("diaBP", "diaBPUnknown");
}

init();
