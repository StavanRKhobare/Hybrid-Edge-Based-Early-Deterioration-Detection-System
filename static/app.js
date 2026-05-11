// DGAT-CrossAttn Frontend Logic

document.addEventListener("DOMContentLoaded", () => {
    // State
    let timelineChart = null;
    let vitalsChart = null;
    let confidenceGauge = null;

    // Elements
    const navLinks = document.querySelectorAll(".nav-item");
    const views = document.querySelectorAll(".view");
    
    // Init
    initNavigation();
    loadModelInfo();
    loadPatientList();
    initGauge();

    // Event Listeners
    document.getElementById("dataset-select").addEventListener("change", loadPatientList);
    document.getElementById("btn-predict-single").addEventListener("click", runSinglePrediction);

    // ── Navigation ──
    function initNavigation() {
        navLinks.forEach(link => {
            link.addEventListener("click", (e) => {
                navLinks.forEach(l => l.classList.remove("active"));
                e.currentTarget.classList.add("active");
                
                const targetId = e.currentTarget.getAttribute("data-target");
                views.forEach(v => v.classList.remove("active"));
                document.getElementById(targetId).classList.add("active");
            });
        });
    }

    // ── API Calls ──
    async function loadModelInfo() {
        try {
            const res = await fetch("/api/model_info");
            const data = await res.json();
            document.getElementById("dash-params").textContent = (data.parameters / 1e6).toFixed(2) + "M";
            
            // Populate Architecture View
            const archContainer = document.getElementById("arch-details");
            archContainer.innerHTML = data.architecture.components.map(comp => `
                <div class="arch-row">
                    <div class="arch-name">${comp.name}</div>
                    <div class="arch-desc">
                        <div class="arch-detail">${comp.detail}</div>
                        <div class="arch-simple">${comp.simple}</div>
                    </div>
                </div>
            `).join("");
        } catch (err) {
            console.error("Failed to load model info", err);
        }
    }

    async function loadPatientList() {
        const dataset = document.getElementById("dataset-select").value;
        const select = document.getElementById("patient-select");
        select.innerHTML = '<option value="">Loading...</option>';
        
        try {
            const res = await fetch(`/api/patients?dataset=${dataset}`);
            const data = await res.json();
            
            select.innerHTML = "";
            data.patients.forEach(p => {
                const opt = document.createElement("option");
                opt.value = p;
                opt.textContent = p;
                select.appendChild(opt);
            });
        } catch (err) {
            select.innerHTML = '<option value="">Error loading</option>';
        }
    }

    // ── Single Patient Analysis ──
    async function runSinglePrediction() {
        const patientFile = document.getElementById("patient-select").value;
        const dataset = document.getElementById("dataset-select").value;
        if (!patientFile) return;

        const btn = document.getElementById("btn-predict-single");
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
        btn.disabled = true;

        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ patient_file: patientFile, dataset: dataset })
            });
            const data = await res.json();
            
            if (data.error) {
                alert("Error: " + data.error);
                return;
            }

            renderSingleResult(data);
        } catch (err) {
            alert("Inference failed.");
        } finally {
            btn.innerHTML = '<i class="fa-solid fa-microscope"></i> Analyze Patient';
            btn.disabled = false;
        }
    }

    function renderSingleResult(data) {
        document.getElementById("single-result-container").classList.remove("hidden");
        
        // Update Info
        document.getElementById("pid-display").textContent = data.patient_id;
        document.getElementById("pat-age").textContent = data.demographics.Age || "Unknown";
        document.getElementById("pat-gender").textContent = data.demographics.Gender || "Unknown";
        document.getElementById("pat-icu").textContent = data.demographics.ICU_Stay_Hours || "0";
        
        const truthEl = document.getElementById("pat-truth");
        if (data.ground_truth) {
            const hasSepsis = data.ground_truth.some(v => v === 1);
            truthEl.textContent = hasSepsis ? "Sepsis Positive" : "Negative";
            truthEl.className = "truth-badge " + (hasSepsis ? "truth-1" : "truth-0");
        } else {
            truthEl.textContent = "Unknown";
            truthEl.className = "truth-badge";
        }

        // Update Gauge
        updateGauge(data.confidence, data.risk_level);

        // Update Charts
        renderTimeline(data.timestep_probs, data.ground_truth);
        renderVitals(data.vitals);
    }

    // ── Charts ──
    Chart.defaults.color = "#5c6370";
    Chart.defaults.font.family = "'IBM Plex Sans', sans-serif";

    function initGauge() {
        const ctx = document.getElementById('confidenceGauge').getContext('2d');
        confidenceGauge = new Chart(ctx, {
            type: 'doughnut',
            data: {
                datasets: [{
                    data: [0, 100],
                    backgroundColor: ['#0d9488', '#e2e4e9'],
                    borderWidth: 0,
                    circumference: 240,
                    rotation: 240,
                }]
            },
            options: {
                cutout: '85%',
                responsive: true,
                maintainAspectRatio: false,
                plugins: { tooltip: { enabled: false }, legend: { enabled: false } },
                animation: { animateRotate: true, animateScale: true }
            }
        });
    }

    function updateGauge(prob, riskLevel) {
        let color = '#10b981'; // Green
        let riskClass = 'risk-low';
        
        if (prob >= 0.3) { color = '#f59e0b'; riskClass = 'risk-mod'; }
        if (prob >= 0.6) { color = '#ef4444'; riskClass = 'risk-high'; }
        if (prob >= 0.8) { color = '#f87171'; riskClass = 'risk-crit'; }

        confidenceGauge.data.datasets[0].data = [prob * 100, 100 - (prob * 100)];
        confidenceGauge.data.datasets[0].backgroundColor = [color, '#e2e4e9'];
        confidenceGauge.update();

        document.getElementById("conf-percentage").textContent = (prob * 100).toFixed(1) + "%";
        document.getElementById("conf-percentage").style.color = color;
        
        const riskEl = document.getElementById("risk-label");
        riskEl.textContent = riskLevel;
        riskEl.className = "risk-pill " + riskClass;
    }

    function renderTimeline(probs, truth) {
        if (timelineChart) timelineChart.destroy();
        const ctx = document.getElementById('timelineChart').getContext('2d');

        const labels = probs.map((_, i) => `Hour ${i+1}`);

        const datasets = [{
            label: 'Sepsis Probability',
            data: probs,
            borderColor: '#0d9488',
            backgroundColor: 'rgba(13, 148, 136, 0.08)',
            fill: true,
            tension: 0.4,
            borderWidth: 2,
            pointRadius: 0,
            pointHitRadius: 10
        }];

        if (truth) {
            datasets.push({
                label: 'Ground Truth',
                data: truth,
                borderColor: 'rgba(220, 38, 38, 0.5)',
                borderDash: [5, 5],
                fill: false,
                tension: 0,
                borderWidth: 2,
                pointRadius: 0
            });
        }

        timelineChart = new Chart(ctx, {
            type: 'line',
            data: { labels, datasets },
            options: {
                responsive: true, maintainAspectRatio: false,
                scales: {
                    y: { min: 0, max: 1, grid: { color: '#e2e4e9' }, ticks: { color: '#5c6370' } },
                    x: { grid: { display: false }, ticks: { color: '#5c6370' } }
                },
                plugins: {
                    legend: { position: 'top', align: 'end', labels: { usePointStyle: true, boxWidth: 8 } }
                }
            }
        });
    }

    function renderVitals(vitals) {
        if (vitalsChart) vitalsChart.destroy();
        const ctx = document.getElementById('vitalsChart').getContext('2d');

        const labels = vitals["HR"].map((_, i) => `H${i+1}`);

        vitalsChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels,
                datasets: [
                    { label: 'Heart Rate', data: vitals["HR"], borderColor: '#dc2626', tension: 0.2, borderWidth: 2, pointRadius: 0 },
                    { label: 'MAP', data: vitals["MAP"], borderColor: '#0d9488', tension: 0.2, borderWidth: 2, pointRadius: 0 },
                    { label: 'Temp', data: vitals["Temp"], borderColor: '#d97706', tension: 0.2, borderWidth: 2, pointRadius: 0 }
                ]
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                spanGaps: true,
                scales: {
                    y: { grid: { color: '#e2e4e9' }, ticks: { color: '#5c6370' } },
                    x: { grid: { display: false }, ticks: { color: '#5c6370' } }
                },
                plugins: {
                    legend: { labels: { usePointStyle: true, boxWidth: 8 } }
                }
            }
        });
    }

});
