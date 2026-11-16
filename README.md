# Mountain Peak Optimization

Gradient ascent on f(x, y) = 20 - (x² + y²), visualised as a 3D Plotly surface.

## Run locally (Flask)

```bash
uv run main.py
```

Open http://127.0.0.1:5000

## Deploy (Netlify)

The deployed site is the static page in `public/index.html`. It runs the same maths as
`MountainOptimizationModel` in `main.py`, ported to JavaScript, so no server is needed.
`netlify.toml` already points Netlify at the `public` folder.

- **Drag and drop:** go to app.netlify.com → *Add new site* → *Deploy manually* and drop the `public` folder.
- **From Git:** push this repo to GitHub, then *Add new site* → *Import an existing project*.
  Netlify reads `netlify.toml` (publish directory `public`, no build command).

If you change the maths in `main.py`, make the same change in `public/index.html`.
