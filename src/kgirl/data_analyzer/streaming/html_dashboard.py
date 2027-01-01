"""
Embedded HTML/JS template for the streaming dashboard.

Uses inline plotly.js (via CDN) and WebSocket client for live updates.
"""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>kgirl Data Analyzer - Live Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1e1e2e;
            color: #cdd6f4;
        }
        .header {
            background: #181825;
            padding: 16px 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #45475a;
        }
        .header h1 { font-size: 20px; color: #89b4fa; }
        .status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 14px;
        }
        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #a6e3a1;
        }
        .status-dot.disconnected { background: #f38ba8; }
        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            padding: 16px;
        }
        .card {
            background: #181825;
            border: 1px solid #45475a;
            border-radius: 8px;
            padding: 16px;
        }
        .card h2 {
            font-size: 14px;
            color: #89b4fa;
            margin-bottom: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
            gap: 12px;
        }
        .metric {
            background: #1e1e2e;
            padding: 12px;
            border-radius: 6px;
            text-align: center;
        }
        .metric .value {
            font-size: 24px;
            font-weight: bold;
            color: #cba6f7;
        }
        .metric .label {
            font-size: 11px;
            color: #a6adc8;
            margin-top: 4px;
        }
        .delta { font-size: 12px; margin-top: 2px; }
        .delta.positive { color: #a6e3a1; }
        .delta.negative { color: #f38ba8; }
        .delta.neutral { color: #a6adc8; }
        .chart-container { width: 100%; min-height: 300px; }
        .log {
            max-height: 200px;
            overflow-y: auto;
            font-family: monospace;
            font-size: 12px;
            padding: 8px;
            background: #1e1e2e;
            border-radius: 4px;
        }
        .log-entry { padding: 2px 0; border-bottom: 1px solid #313244; }
        .log-entry .time { color: #89b4fa; }
        .full-width { grid-column: 1 / -1; }
    </style>
</head>
<body>
    <div class="header">
        <h1>kgirl Data Analyzer - Live Dashboard</h1>
        <div class="status">
            <div class="status-dot" id="statusDot"></div>
            <span id="statusText">Connecting...</span>
        </div>
    </div>
    <div class="grid">
        <div class="card">
            <h2>Dataset Metrics</h2>
            <div class="metric-grid" id="metrics"></div>
        </div>
        <div class="card">
            <h2>Analysis Log</h2>
            <div class="log" id="log"></div>
        </div>
        <div class="card full-width">
            <h2>Distribution</h2>
            <div class="chart-container" id="chart-distribution"></div>
        </div>
        <div class="card">
            <h2>Correlations</h2>
            <div class="chart-container" id="chart-correlation"></div>
        </div>
        <div class="card">
            <h2>Anomalies</h2>
            <div class="chart-container" id="chart-anomalies"></div>
        </div>
    </div>

    <script>
    const WS_URL = `ws://${window.location.host}/ws`;
    let ws = null;
    let reconnectTimer = null;

    function connect() {
        ws = new WebSocket(WS_URL);

        ws.onopen = () => {
            document.getElementById('statusDot').classList.remove('disconnected');
            document.getElementById('statusText').textContent = 'Connected';
            addLog('Connected to server');
        };

        ws.onclose = () => {
            document.getElementById('statusDot').classList.add('disconnected');
            document.getElementById('statusText').textContent = 'Disconnected';
            addLog('Disconnected. Reconnecting...');
            reconnectTimer = setTimeout(connect, 3000);
        };

        ws.onerror = (err) => {
            addLog('WebSocket error');
        };

        ws.onmessage = (event) => {
            try {
                const msg = JSON.parse(event.data);
                handleMessage(msg);
            } catch (e) {
                console.error('Parse error:', e);
            }
        };
    }

    function handleMessage(msg) {
        if (msg.type === 'analysis_update') {
            updateMetrics(msg.data);
            updateCharts(msg.data);
            addLog(`Analysis #${msg.data.analysis_number}: ${msg.data.current.row_count} rows`);
        } else if (msg.type === 'status') {
            addLog(`Status: ${msg.data.message || 'OK'}`);
        } else if (msg.type === 'file_changed') {
            addLog(`File changed: ${msg.data.path}`);
        }
    }

    function updateMetrics(data) {
        const c = data.current;
        const d = data.deltas;
        const metricsHtml = [
            metricCard('Rows', c.row_count, d?.row_count_change),
            metricCard('Columns', c.column_count, null),
            metricCard('Anomalies', c.anomalies?.length || 0, d?.anomaly_count_change),
            metricCard('Insights', c.insights?.length || 0, d?.insight_count_change),
            metricCard('Correlations', c.correlations?.length || 0, d?.correlation_count_change),
            metricCard('Analysis #', data.analysis_number, null),
        ].join('');
        document.getElementById('metrics').innerHTML = metricsHtml;
    }

    function metricCard(label, value, delta) {
        let deltaHtml = '';
        if (delta !== null && delta !== undefined) {
            const cls = delta > 0 ? 'positive' : delta < 0 ? 'negative' : 'neutral';
            const sign = delta > 0 ? '+' : '';
            deltaHtml = `<div class="delta ${cls}">${sign}${delta}</div>`;
        }
        return `<div class="metric"><div class="value">${value}</div><div class="label">${label}</div>${deltaHtml}</div>`;
    }

    function updateCharts(data) {
        // Distribution chart
        if (data.chart_distribution) {
            Plotly.react('chart-distribution',
                data.chart_distribution.data,
                data.chart_distribution.layout);
        }
        // Correlation chart
        if (data.chart_correlation) {
            Plotly.react('chart-correlation',
                data.chart_correlation.data,
                data.chart_correlation.layout);
        }
        // Anomaly chart
        if (data.chart_anomalies) {
            Plotly.react('chart-anomalies',
                data.chart_anomalies.data,
                data.chart_anomalies.layout);
        }
    }

    function addLog(message) {
        const log = document.getElementById('log');
        const time = new Date().toLocaleTimeString();
        log.innerHTML = `<div class="log-entry"><span class="time">[${time}]</span> ${message}</div>` + log.innerHTML;
        // Keep only last 50 entries
        while (log.children.length > 50) {
            log.removeChild(log.lastChild);
        }
    }

    connect();
    </script>
</body>
</html>"""


def get_dashboard_html() -> str:
    """Return the dashboard HTML template."""
    return DASHBOARD_HTML
