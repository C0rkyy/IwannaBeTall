# IwannaBeTall — Interactive Body Height Scaling Tool

A frontend-only web application that captures a full-body photo (via webcam or file upload), detects body pose using TensorFlow.js MoveNet, and applies a proportional vertical height transformation.

## Features

- **Live webcam** feed with real-time pose detection (MoveNet Lightning)
- **Silhouette guide overlay** — shows where to stand
- **Auto-capture** — snaps automatically when your body is aligned in the frame
- **Manual capture** and **photo upload** fallback
- **Height transformation** — scales the body region vertically based on `targetHeight / currentHeight`
- **Side-by-side comparison** — original vs. transformed
- **Download** the transformed image as PNG
- No backend — runs entirely in the browser

## How to Run Locally

The app requires HTTPS or `localhost` for webcam access (`getUserMedia`).

### Option A — Simple HTTP Server (Python)

```bash
cd IwannaBeTall
python -m http.server 8000
```

Open **http://localhost:8000** in Chrome or Edge.

### Option B — Node.js serve

```bash
npx serve .
```

Open the URL printed in the terminal (usually http://localhost:3000).

### Option C — VS Code Live Server

1. Install the **Live Server** extension in VS Code.
2. Right-click `index.html` → **Open with Live Server**.

> **Note:** If using the webcam, the page must be served over `localhost` or HTTPS. Opening the HTML file directly via `file://` will block camera access.

## How to Deploy on CranL (Static Hosting)

1. Ensure you have these files in your project root:
   - `index.html`
   - `style.css`
   - `script.js`
2. Upload all three files to your CranL static site.
3. No build step required — the app is pure HTML/CSS/JS.
4. All external dependencies (TensorFlow.js, Google Fonts) are loaded via CDN.

## Architecture

```
index.html          HTML structure, CDN script tags
style.css           Dark-theme UI, layout, animations
script.js           All application logic (5 modules)
  ├─ Camera         getUserMedia, frame capture, file upload
  ├─ Detector       TF.js MoveNet pose detection
  ├─ Guide          Silhouette overlay, alignment, auto-capture
  ├─ Scaler         Three-band vertical height transformation
  └─ UI             DOM events, feedback, state management
```

### Scaling Algorithm

The height transformation uses a **three-band vertical scaling** approach:

1. **Top band** (above head) — copied unchanged
2. **Body band** (head → feet) — vertically scaled by `scaleFactor`
3. **Bottom band** (below feet) — shifted down, unchanged

Width is preserved throughout. The body region is uniformly stretched/compressed vertically, preserving horizontal proportions.

```
scaleFactor = targetHeight / currentHeight
```

## Browser Compatibility

- Chrome 90+ (recommended)
- Edge 90+
- Firefox 90+
- Safari 15+ (WebGL backend may be slower)

WebGL is required for TensorFlow.js. If the pose detection model fails to load, the app falls back to manual mode with estimated body bounds.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| UI | Vanilla HTML5 / CSS3 |
| Logic | Vanilla JavaScript (ES2020+) |
| Pose Detection | TensorFlow.js + MoveNet Lightning |
| Image Processing | HTML5 Canvas 2D API |
| Typography | Inter (Google Fonts CDN) |

## License

MIT
