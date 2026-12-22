import math

from flask import Flask, jsonify, render_template_string, request  # type: ignore
import numpy as np

app = Flask(__name__)

DEFAULTS = {"x_start": -3.0, "y_start": -3.0, "lr": 0.1, "epochs": 15}

# Allowed ranges for each input: (min, max). Keeps the maths finite and the plot readable.
LIMITS = {
    "x_start": (-10.0, 10.0),
    "y_start": (-10.0, 10.0),
    "lr": (0.0001, 1.5),
    "epochs": (0, 200),
}


# Mountain Optimization Model matching exact numerical calculations
class MountainOptimizationModel:
    def __init__(self, x_start, y_start, lr, epochs):
        self.x = x_start
        self.y = y_start
        self.lr = lr
        self.epochs = epochs

    @staticmethod
    def mountain_function(x, y):
        return 20 - (x**2 + y**2)

    @staticmethod
    def compute_gradient(x, y):
        # First partial derivatives: df/dx = -2x, df/dy = -2y
        return -2 * x, -2 * y

    @staticmethod
    def compute_second_derivatives():
        # Second partial derivatives (differentiate again):
        # d2f/dx2 = -2, d2f/dy2 = -2, d2f/dxdy = 0
        return -2, -2, 0

    @classmethod
    def second_derivative_test(cls):
        # D = fxx * fyy - fxy^2. If D > 0 and fxx < 0 the critical point (0, 0) is a maximum.
        fxx, fyy, fxy = cls.compute_second_derivatives()
        D = fxx * fyy - fxy ** 2
        if D > 0 and fxx < 0:
            verdict = "maximum (peak)"
        elif D > 0:
            verdict = "minimum"
        elif D < 0:
            verdict = "saddle point"
        else:
            verdict = "test inconclusive"
        return {"fxx": fxx, "fyy": fyy, "fxy": fxy, "D": D, "verdict": verdict}

    def run_optimization(self):
        x_path = [round(self.x, 3)]
        y_path = [round(self.y, 3)]
        z_path = [round(self.mountain_function(self.x, self.y), 3)]

        for _ in range(self.epochs):
            df_dx, df_dy = self.compute_gradient(self.x, self.y)
            self.x = self.x + self.lr * df_dx  # Gradient Ascent Update
            self.y = self.y + self.lr * df_dy
            z = self.mountain_function(self.x, self.y)

            x_path.append(round(self.x, 3))
            y_path.append(round(self.y, 3))
            z_path.append(round(z, 3))

        return x_path, y_path, z_path


def parse_params(source):
    """Read and validate inputs. Returns (params, errors) where errors maps field -> message."""
    params, errors = {}, {}
    for field, default in DEFAULTS.items():
        raw = source.get(field, default)
        lo, hi = LIMITS[field]
        try:
            if isinstance(raw, str):
                raw = raw.strip()
                if raw == "":
                    raise ValueError
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError
            if field == "epochs":
                if not value.is_integer():
                    errors[field] = "Steps must be a whole number."
                    continue
                value = int(value)
        except (TypeError, ValueError):
            errors[field] = "Enter a valid number."
            continue
        if not lo <= value <= hi:
            errors[field] = f"Must be between {lo:g} and {hi:g}."
            continue
        params[field] = value
    return params, errors


def describe_behaviour(lr):
    # Each step multiplies the distance from the peak by |1 - 2α|.
    factor = abs(1 - 2 * lr)
    if lr == 0.5:
        return "Reaches the peak in one step (α = 0.5)."
    if factor < 1:
        kind = "smoothly" if lr < 0.5 else "while zig-zagging"
        return f"Converges {kind} — distance shrinks ×{factor:.3g} per step."
    if factor == 1:
        return "Oscillates forever — distance never shrinks (α = 1)."
    return f"Diverges — distance grows ×{factor:.3g} per step. Lower α."


def build_result(params):
    optimizer = MountainOptimizationModel(
        params["x_start"], params["y_start"], params["lr"], params["epochs"]
    )
    x_path, y_path, z_path = optimizer.run_optimization()

    # Size the terrain so the whole path always sits on it.
    extent = max(4.0, max(abs(v) for v in x_path + y_path) * 1.1)
    grid = np.linspace(-extent, extent, 40)
    X_surf, Y_surf = np.meshgrid(grid, grid)
    Z_surf = MountainOptimizationModel.mountain_function(X_surf, Y_surf)

    return {
        "surf_x": grid.round(4).tolist(),
        "surf_y": grid.round(4).tolist(),
        "surf_z": Z_surf.round(4).tolist(),
        "path_x": x_path,
        "path_y": y_path,
        "path_z": z_path,
        "behaviour": describe_behaviour(params["lr"]),
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Mountain Peak Optimization</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        * { box-sizing: border-box; }
        body { font-family: 'Segoe UI', sans-serif; background: #f8fafc; margin: 0; padding: 20px; }
        h2 { text-align: center; color: #0f172a; margin-top: 0; }
        .container { display: flex; gap: 20px; max-width: 1200px; margin: auto; align-items: stretch; }
        .controls { background: white; padding: 25px; border-radius: 10px; border: 1px solid #cbd5e1; width: 340px; flex-shrink: 0; }
        .graph { background: white; border-radius: 10px; border: 1px solid #cbd5e1; flex: 1; min-width: 0; height: 600px; overflow: hidden; }
        label { display: flex; justify-content: space-between; margin-top: 12px; font-weight: bold; color: #334155; }
        label .val { font-weight: normal; color: #64748b; font-variant-numeric: tabular-nums; }
        .field { display: flex; gap: 8px; align-items: center; margin-top: 4px; }
        .field input[type=range] { flex: 1; min-width: 0; accent-color: #2563eb; }
        .field input[type=number] { width: 90px; padding: 6px 8px; border: 1px solid #cbd5e1; border-radius: 5px; }
        .field input.invalid { border-color: #dc2626; background: #fef2f2; }
        .error { color: #dc2626; font-size: 12px; min-height: 0; margin-top: 2px; }
        button { width: 100%; background: #2563eb; color: white; border: none; padding: 10px; border-radius: 5px; cursor: pointer; margin-top: 16px; font-weight: bold; }
        button:hover { background: #1d4ed8; }
        .calc-box { margin-top: 15px; background: #eff6ff; padding: 12px; border-radius: 5px; font-size: 13px; border-left: 4px solid #2563eb; }
        .calc-box p { margin: 6px 0; }
        .calc-box.stale { opacity: .55; }
        .status { font-size: 12px; color: #64748b; margin-top: 8px; min-height: 16px; }
        @media (max-width: 860px) {
            body { padding: 12px; }
            .container { flex-direction: column; }
            .controls { width: 100%; }
            .graph { height: 70vh; min-height: 380px; }
        }
    </style>
</head>
<body>

    <h2>⛰️ BSAI Model: Mountain Peak Optimization (Multivariable Calculus)</h2>

    <div class="container">
        <div class="controls">
            <h3>Calculations & Parameters</h3>
            <form method="POST" id="params-form" novalidate>
                {% for f in fields %}
                <label for="{{ f.name }}">{{ f.label }}</label>
                <div class="field">
                    <input type="range" data-for="{{ f.name }}" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ values[f.name] }}" aria-label="{{ f.label }} slider">
                    <input type="number" id="{{ f.name }}" name="{{ f.name }}" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ values[f.name] }}" class="{{ 'invalid' if errors.get(f.name) }}">
                </div>
                <div class="error" id="{{ f.name }}-error">{{ errors.get(f.name, '') }}</div>
                {% endfor %}

                <button type="submit">Recalculate & Climb</button>
            </form>
            <div class="status" id="status">Diagram updates live as you type or drag.</div>

            <div class="calc-box" id="calc-box">
                <p><b>Function:</b> f(x, y) = 20 - (x² + y²)</p>
                <p><b>Start:</b> (<span id="start-x"></span>, <span id="start-y"></span>) &nbsp; z = <span id="start-z"></span></p>
                <p><b>Final Pos:</b> (<span id="final-x"></span>, <span id="final-y"></span>)</p>
                <p><b>Peak Height (z):</b> <span id="final-z"></span></p>
                <p><b>1st derivatives:</b> f<sub>x</sub> = -2x, &nbsp; f<sub>y</sub> = -2y</p>
                <p><b>Formula:</b> x<sub>new</sub> = x + α·f<sub>x</sub> = x + α(-2x)</p>
                <p><b>2nd derivatives:</b> f<sub>xx</sub> = {{ test.fxx }}, &nbsp; f<sub>yy</sub> = {{ test.fyy }}, &nbsp; f<sub>xy</sub> = {{ test.fxy }}</p>
                <p><b>2nd derivative test:</b> D = f<sub>xx</sub>·f<sub>yy</sub> − f<sub>xy</sub>² = {{ test.D }}
                   → (0, 0) is a <b>{{ test.verdict }}</b>, z = 20</p>
                <p><b>Behaviour:</b> <span id="behaviour"></span></p>
            </div>
        </div>

        <div class="graph" id="plotly-graph"></div>
    </div>

    <script>
        var initial = {{ result | tojson }};
        var graph = document.getElementById('plotly-graph');
        var form = document.getElementById('params-form');
        var statusEl = document.getElementById('status');
        var calcBox = document.getElementById('calc-box');

        function render(r) {
            var surfaceTrace = {
                z: r.surf_z, x: r.surf_x, y: r.surf_y,
                type: 'surface', colorscale: 'Earth', opacity: 0.7,
                name: 'Mountain Terrain', showscale: false
            };
            var pathTrace = {
                x: r.path_x, y: r.path_y, z: r.path_z,
                mode: 'lines+markers',
                marker: { size: 5, color: 'red' },
                line: { color: 'red', width: 4 },
                type: 'scatter3d',
                name: 'Calculated Path'
            };
            var layout = {
                title: 'Multivariable Gradient Ascent Path',
                scene: {
                    xaxis: {title: 'X'}, yaxis: {title: 'Y'}, zaxis: {title: 'Elevation (z)'},
                    aspectmode: 'manual', aspectratio: {x: 1, y: 1, z: 0.8},
                    camera: { eye: {x: 1.5, y: 1.5, z: 1.1} }
                },
                margin: {l: 0, r: 0, b: 0, t: 40},
                legend: { x: 0, y: 1 },
                uirevision: 'keep-camera'   // keep the user's rotation/zoom between updates
            };
            Plotly.react(graph, [surfaceTrace, pathTrace], layout, {responsive: true});

            var last = r.path_x.length - 1;
            document.getElementById('start-x').textContent = r.path_x[0];
            document.getElementById('start-y').textContent = r.path_y[0];
            document.getElementById('start-z').textContent = r.path_z[0];
            document.getElementById('final-x').textContent = r.path_x[last];
            document.getElementById('final-y').textContent = r.path_y[last];
            document.getElementById('final-z').textContent = r.path_z[last];
            document.getElementById('behaviour').textContent = r.behaviour;
            calcBox.classList.remove('stale');
        }

        function showErrors(errors) {
            form.querySelectorAll('input[type=number]').forEach(function (inp) {
                var msg = errors[inp.name] || '';
                document.getElementById(inp.name + '-error').textContent = msg;
                inp.classList.toggle('invalid', !!msg);
            });
        }

        var timer = null, requestId = 0;
        function update() {
            var id = ++requestId;
            var payload = {};
            form.querySelectorAll('input[type=number]').forEach(function (inp) { payload[inp.name] = inp.value; });
            statusEl.textContent = 'Calculating…';
            fetch('/api/optimize', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload)
            })
            .then(function (res) { return res.json(); })
            .then(function (data) {
                if (id !== requestId) return;          // a newer request is in flight
                showErrors(data.errors || {});
                if (data.result) {
                    render(data.result);
                    statusEl.textContent = 'Diagram updates live as you type or drag.';
                } else {
                    calcBox.classList.add('stale');
                    statusEl.textContent = 'Fix the highlighted field to update the diagram.';
                }
            })
            .catch(function () {
                if (id !== requestId) return;
                statusEl.textContent = 'Could not reach the server.';
            });
        }
        function scheduleUpdate() { clearTimeout(timer); timer = setTimeout(update, 150); }

        // Keep each slider and number box in sync, and recalculate on any change.
        form.querySelectorAll('input[type=range]').forEach(function (slider) {
            var box = document.getElementById(slider.dataset.for);
            slider.addEventListener('input', function () { box.value = slider.value; scheduleUpdate(); });
            box.addEventListener('input', function () {
                if (box.value !== '' && isFinite(box.value)) slider.value = box.value;
                scheduleUpdate();
            });
        });
        form.addEventListener('submit', function (e) { e.preventDefault(); clearTimeout(timer); update(); });

        if (initial) { render(initial); } else { calcBox.classList.add('stale'); }
    </script>
</body>
</html>
"""

FIELDS = [
    {"name": "x_start", "label": "Start X Position (x₀)", "step": 0.1},
    {"name": "y_start", "label": "Start Y Position (y₀)", "step": 0.1},
    {"name": "lr", "label": "Learning Rate (α)", "step": 0.01},
    {"name": "epochs", "label": "Steps (Epochs)", "step": 1},
]
for _f in FIELDS:
    _f["min"], _f["max"] = LIMITS[_f["name"]]
    if _f["name"] == "lr":
        _f["min"] = 0.01  # slider minimum; the number box still accepts smaller positive values


@app.route('/', methods=['GET', 'POST'])
def index():
    source = request.form if request.method == 'POST' else DEFAULTS
    params, errors = parse_params(source)
    values = {k: (source.get(k, DEFAULTS[k])) for k in DEFAULTS}
    result = None if errors else build_result(params)
    return render_template_string(
        HTML_TEMPLATE, fields=FIELDS, values=values, errors=errors, result=result,
        test=MountainOptimizationModel.second_derivative_test(),
    )


@app.route('/api/optimize', methods=['POST'])
def api_optimize():
    params, errors = parse_params(request.get_json(silent=True) or {})
    if errors:
        return jsonify({"errors": errors, "result": None})
    return jsonify({"errors": {}, "result": build_result(params)})


if __name__ == '__main__':
    app.run(debug=True)
