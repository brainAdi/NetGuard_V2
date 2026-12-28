import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  LinearScale,
  Tooltip,
} from "chart.js";
import { forwardRef, useEffect, useState } from "react";
import { Bar } from "react-chartjs-2";

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip);

const TICK = "#A1A1A6";
const GRID = "#1D1D20";
const RF_COLOR = "#6149DE";
const XGB_COLOR = "#A08CFF";
const MONO = { family: "Geist Mono", size: 11 };

const valueLabelPlugin = {
  id: "accuracyBarLabels",
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    const meta = chart.getDatasetMeta(0);
    if (!meta?.data?.length) return;
    ctx.save();
    ctx.fillStyle = "#F2F2F3";
    ctx.font = '500 12px "Geist Mono", ui-monospace, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    meta.data.forEach((bar, i) => {
      const val = chart.data.datasets[0].data[i];
      if (typeof val === "number") {
        ctx.fillText(`${val.toFixed(4)}%`, bar.x, bar.y - 6);
      }
    });
    ctx.restore();
  },
};

function fmtPct(value) {
  return `${(value * 100).toFixed(4)}%`;
}

const ModelComparison = forwardRef(function ModelComparison({ httpUrl }, ref) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;

    async function loadComparison() {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${httpUrl}/models/comparison`);
        if (!res.ok) {
          let detail = `Failed to load comparison (${res.status})`;
          try {
            const body = await res.json();
            if (body?.detail) detail = body.detail;
          } catch {
            // ignore non-JSON error bodies
          }
          throw new Error(detail);
        }
        const json = await res.json();
        if (!cancelled) setData(json);
      } catch (err) {
        if (!cancelled) setError(err.message || "Unable to fetch model comparison results.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadComparison();
    return () => {
      cancelled = true;
    };
  }, [httpUrl]);

  const models = data?.models ?? [];
  const pctValues = models.map((m) => m.accuracy * 100);
  const minPct = pctValues.length ? Math.min(...pctValues) : 99;
  const yMin = Math.max(0, Math.floor((minPct - 0.05) * 100) / 100);

  const chartData = {
    labels: models.map((m) => `${m.name} (${fmtPct(m.accuracy)})`),
    datasets: [
      {
        label: "Test Accuracy (%)",
        data: pctValues,
        backgroundColor: models.map((m) =>
          m.name === "Random Forest" ? RF_COLOR : XGB_COLOR
        ),
        borderRadius: 6,
        barThickness: 56,
      },
    ],
  };

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    layout: { padding: { top: 24 } },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: "#19191C",
        borderColor: "#1D1D20",
        borderWidth: 1,
        titleColor: "#F2F2F3",
        bodyColor: "#C9BEFF",
        callbacks: {
          label: (ctx) => `Accuracy: ${ctx.parsed.y.toFixed(4)}%`,
        },
      },
    },
    scales: {
      x: {
        grid: { display: false },
        border: { color: GRID },
        ticks: { color: "#F2F2F3", font: MONO, padding: 8 },
      },
      y: {
        min: yMin,
        max: 100,
        border: { display: false },
        grid: { color: GRID, drawTicks: false },
        ticks: {
          color: TICK,
          font: MONO,
          padding: 10,
          maxTicksLimit: 5,
          callback: (v) => `${Number(v).toFixed(2)}%`,
        },
      },
    },
  };

  const diffPct = data ? (data.accuracy_difference * 100).toFixed(4) : null;
  const isTied = data ? data.accuracy_difference < 1e-8 : false;

  return (
    <section
      ref={ref}
      id="model-comparison"
      className="block"
      data-enter
      aria-labelledby="compare-h"
    >
      <div className="block-head">
        <h2 id="compare-h">ML Model Performance Comparison</h2>
        {data && (
          <span className="muted mono compare-meta">
            {data.test_rows.toLocaleString()} held-out test flows
          </span>
        )}
      </div>

      {loading && (
        <div className="panel compare-state" role="status">
          Loading model evaluation results…
        </div>
      )}

      {!loading && error && (
        <div className="panel compare-state compare-error" role="alert">
          {error}
        </div>
      )}

      {!loading && !error && data && (
        <div className="compare-stack">
          <div className="panel compare-banner">
            {isTied ? (
              <span>
                <strong>Random Forest</strong> and <strong>XGBoost</strong> achieved identical test accuracy (
                <code className="mono">{fmtPct(models[0]?.accuracy ?? 0)}</code>).
              </span>
            ) : (
              <span>
                <strong>{data.higher_accuracy_model}</strong> achieved higher test accuracy by{" "}
                <code className="mono">+{diffPct}%</code>
              </span>
            )}
          </div>

          <div className="compare-grid">
            {models.map((model) => {
              const isWinner = !isTied && model.name === data.higher_accuracy_model;
              const isRf = model.name === "Random Forest";
              return (
                <article
                  key={model.name}
                  className={`panel compare-card ${isWinner ? "compare-card-win" : ""}`}
                >
                  <div className="compare-card-head">
                    <span className="compare-title">
                      <i
                        className={isRf ? "k-normal" : "k-xgb"}
                        aria-hidden="true"
                      />
                      {model.name}
                    </span>
                    {isWinner && <span className="compare-badge">Higher Accuracy</span>}
                  </div>

                  <p className="compare-acc mono">{fmtPct(model.accuracy)}</p>
                  <p className="compare-sub">Test accuracy</p>

                  <dl className="compare-metrics">
                    <div>
                      <dt>Precision</dt>
                      <dd className="mono">{fmtPct(model.precision)}</dd>
                    </div>
                    <div>
                      <dt>Recall</dt>
                      <dd className="mono">{fmtPct(model.recall)}</dd>
                    </div>
                    <div>
                      <dt>F1-Score</dt>
                      <dd className="mono">{fmtPct(model.f1)}</dd>
                    </div>
                    <div>
                      <dt>Inference</dt>
                      <dd className="mono">{model.inference_ms.toFixed(2)} ms</dd>
                    </div>
                  </dl>
                </article>
              );
            })}
          </div>

          <div className="panel compare-chart-panel">
            <div className="panel-head">
              <h3>Accuracy Comparison (%)</h3>
              <p className="key">
                <span><i className="k-normal" />Random Forest</span>
                <span><i className="k-xgb" />XGBoost</span>
              </p>
            </div>
            <div className="compare-chart-wrap">
              <Bar data={chartData} options={chartOptions} plugins={[valueLabelPlugin]} />
            </div>
          </div>
        </div>
      )}
    </section>
  );
});

export default ModelComparison;
