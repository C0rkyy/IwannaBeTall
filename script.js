/**
 * ================================================================
 * IwannaBeTall — Interactive Body Height Scaling Tool
 * ================================================================
 *
 * A frontend-only application that captures a full-body photo (via
 * webcam or file upload), detects pose keypoints using TensorFlow.js
 * MoveNet, and applies a proportional vertical height transformation.
 *
 * Architecture (4 modules):
 *   1. Camera    — Webcam access (getUserMedia) & photo upload
 *   2. Detector  — Pose detection via TF.js MoveNet Lightning
 *   3. Guide     — Silhouette overlay, alignment checking, auto-capture
 *   4. Scaler    — Height transformation using Canvas 2D
 *   5. UI        — DOM interactions, feedback, state management
 *
 * Flow:
 *   Camera/Upload → Pose Detection → Alignment Check → Auto/Manual Capture
 *   → Height Input → Scale Factor → Vertical Transformation → Result
 *
 * ================================================================
 */
'use strict';

/* =================================================================
 * CONFIGURATION CONSTANTS
 * ================================================================= */
const CONFIG = {
    /* Camera stream constraints */
    camera: {
        width:      640,
        height:     480,
        facingMode: 'user',  // Front-facing (selfie) camera
    },

    /* Pose detection thresholds */
    detection: {
        minScore:       0.3,   // Minimum keypoint confidence (0–1)
        ankleMinScore:  0.5,   // Stricter threshold for ankle keypoints (15 & 16)
        safetyFloorPx:  30,    // Feet must be ≥ this many px above canvas bottom edge
        // Keypoint indices required for "full body detected"
        // 0=nose, 5/6=shoulders, 11/12=hips, 15/16=ankles
        requiredIndices: [0, 5, 6, 11, 12, 15, 16],
    },

    /* Silhouette guide sizing (fractions of canvas dimensions) */
    guide: {
        topMargin:     0.04,   // 4% gap from top
        bottomMargin:  0.03,   // 3% gap from bottom
        widthFraction: 0.55,   // Guide width = 55% of canvas width
    },

    /* Auto-capture behaviour */
    autoCapture: {
        holdDuration:      2000,  // ms of continuous alignment before countdown
        countdownSteps:    3,     // 3… 2… 1… snap
        stabilityDuration: 500,   // ms of stable full-body alignment before auto-capture
    },

    /* Validation limits for height inputs */
    height: { min: 50, max: 300 },

    /* Overlay / skeleton colours */
    colors: {
        guideDefault:  'rgba(0, 200, 255, 0.55)',
        guideAligned:  'rgba(0, 255, 120, 0.75)',
        overlayBg:     'rgba(0, 0, 0, 0.40)',
        keypoint:      'rgba(0, 255, 200, 0.80)',
        skeleton:      'rgba(0, 200, 255, 0.45)',
    },
};


/* =================================================================
 * APPLICATION STATE
 * Mutable runtime state — single source of truth for the app.
 * ================================================================= */
const state = {
    /* Camera / stream */
    cameraActive: false,
    stream:       null,

    /* Pose detector (TF.js MoveNet) */
    detector:        null,
    detectorLoading: false,
    detectorReady:   false,

    /* Current frame detection results */
    currentPose: null,   // Full pose object from estimatePoses()
    bodyBounds:  null,   // { top, bottom, left, right } in px

    /* Alignment tracking (for auto-capture) */
    isAligned:    false,
    alignedSince: null,  // timestamp when alignment started

    /* Countdown state */
    countdownActive:  false,
    countdownTimerId: null,

    /* Auto-capture guard (prevents re-capture once captured) */
    autoCaptured: false,

    /* Stable-alignment timestamp (500 ms stability buffer) */
    stableAlignedSince: null,

    /* Captured image data */
    capturedImageData:  null,  // ImageData object
    capturedBodyBounds: null,  // Body bounds at capture time
    capturedKeypoints:  null,  // Mirrored keypoint coords saved at capture time

    /* Animation loop handle */
    animFrameId: null,

    /* Height-growth animation state */
    animScaleRAF:   null,   // requestAnimationFrame ID for the growth animation
    animSrcCanvas:  null,   // Cached source canvas for the animation (avoids re-creating each frame)
    animRunning:    false,  // True while the growth animation is playing

    /* Overall app mode */
    mode: 'idle',  // idle | camera | captured | transformed
};


/* =================================================================
 * DOM REFERENCES
 * Cached once on init to avoid repeated querySelector calls.
 * ================================================================= */
const DOM = {};

function cacheDOMRefs() {
    // Video & canvas elements
    DOM.video            = document.getElementById('webcam');
    DOM.overlayCanvas    = document.getElementById('overlay-canvas');
    DOM.overlayCtx       = DOM.overlayCanvas.getContext('2d');
    DOM.processingCanvas = document.getElementById('processing-canvas');
    DOM.processingCtx    = DOM.processingCanvas.getContext('2d');

    // Camera area UI
    DOM.cameraWrapper       = document.getElementById('camera-wrapper');
    DOM.cameraPlaceholder   = document.getElementById('camera-placeholder');
    DOM.alignmentIndicator  = document.getElementById('alignment-indicator');
    DOM.alignmentText       = document.getElementById('alignment-text');
    DOM.flashOverlay        = document.getElementById('flash-overlay');

    // Height HUD (in-camera overlay during animation)
    DOM.heightHud       = document.getElementById('height-hud');
    DOM.hudHeightValue  = document.getElementById('hud-height-value');
    DOM.hudProgressBar  = document.getElementById('hud-progress-bar');

    // Audio
    DOM.growthSound = document.getElementById('growth-sound');

    // Inputs
    DOM.currentHeight = document.getElementById('current-height');
    DOM.targetHeight  = document.getElementById('target-height');
    DOM.liveScale     = document.getElementById('live-scale-preview');

    // Buttons
    DOM.btnStartCamera = document.getElementById('btn-start-camera');
    DOM.btnCapture     = document.getElementById('btn-capture');
    DOM.fileUpload     = document.getElementById('file-upload');
    DOM.btnApply       = document.getElementById('btn-apply');
    DOM.btnReset       = document.getElementById('btn-reset');
    DOM.btnDownload    = document.getElementById('btn-download');
    DOM.btnNew         = document.getElementById('btn-new');

    // Post-transform panel
    DOM.postTransformPanel = document.getElementById('post-transform-panel');
    DOM.transformInfoLabel = document.getElementById('transform-info-label');

    // Status
    DOM.statusDot  = document.querySelector('.status-dot');
    DOM.statusText = document.querySelector('.status-text');
}


/* =================================================================
 * 1. CAMERA HANDLING MODULE
 *
 * Manages webcam access via getUserMedia(), video playback,
 * frame capture to canvas, and photo-file upload fallback.
 * ================================================================= */
const Camera = {

    /**
     * Request webcam access and start the live video feed.
     * On success, starts the detection loop.
     */
    async start() {
        try {
            UI.setStatus('loading', 'Requesting camera access…');

            const constraints = {
                video: {
                    width:      { ideal: CONFIG.camera.width },
                    height:     { ideal: CONFIG.camera.height },
                    facingMode: CONFIG.camera.facingMode,
                },
                audio: false,
            };

            state.stream = await navigator.mediaDevices.getUserMedia(constraints);
            DOM.video.srcObject = state.stream;

            /* Wait for the video metadata to be ready */
            await new Promise(resolve => {
                DOM.video.onloadedmetadata = () => { DOM.video.play(); resolve(); };
            });

            /* Match canvas internals to the actual video resolution */
            const vw = DOM.video.videoWidth;
            const vh = DOM.video.videoHeight;
            DOM.overlayCanvas.width  = vw;
            DOM.overlayCanvas.height = vh;
            DOM.processingCanvas.width  = vw;
            DOM.processingCanvas.height = vh;

            /* Show video, hide placeholder */
            DOM.video.hidden = false;
            DOM.cameraPlaceholder.hidden = true;

            state.cameraActive = true;
            state.mode = 'camera';

            DOM.btnCapture.disabled = false;
            DOM.btnStartCamera.innerHTML =
                `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                      stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="3" width="18" height="18" rx="2"/>
                    <rect x="8" y="8" width="8" height="8" rx="1" fill="currentColor"/>
                 </svg> Stop Camera`;

            UI.setStatus('active', 'Camera active — position yourself in the guide');

            /* Begin the real-time detection + rendering loop */
            Detector.startLoop();

        } catch (err) {
            console.error('Camera error:', err);
            const msg = err.name === 'NotAllowedError'
                ? 'Camera permission denied. Please upload a photo instead.'
                : err.name === 'NotFoundError'
                    ? 'No camera found. Please upload a photo instead.'
                    : `Camera error: ${err.message}`;
            UI.setStatus('error', msg);
        }
    },

    /**
     * Stop the webcam stream and clean up.
     */
    stop() {
        if (state.stream) {
            state.stream.getTracks().forEach(t => t.stop());
            state.stream = null;
        }
        if (state.animFrameId) {
            cancelAnimationFrame(state.animFrameId);
            state.animFrameId = null;
        }

        DOM.video.srcObject = null;
        DOM.video.hidden = true;
        state.cameraActive = false;
        DOM.btnCapture.disabled = true;
        DOM.alignmentIndicator.classList.add('hidden');

        DOM.btnStartCamera.innerHTML =
            `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                  stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1
                         2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                <circle cx="12" cy="13" r="4"/>
             </svg> Start Camera`;

        if (state.mode === 'camera') {
            state.mode = 'idle';
            DOM.cameraPlaceholder.hidden = false;
            UI.setStatus('idle', 'Ready — Start camera or upload a photo');
        }
    },

    /**
     * Capture the current video frame to the processing canvas.
     * Mirrors the image (selfie view) and stores it as ImageData.
     */
    captureFrame() {
        const vw = DOM.video.videoWidth;
        const vh = DOM.video.videoHeight;

        DOM.processingCanvas.width  = vw;
        DOM.processingCanvas.height = vh;

        /* Draw mirrored so capture matches what the user sees */
        DOM.processingCtx.save();
        DOM.processingCtx.translate(vw, 0);
        DOM.processingCtx.scale(-1, 1);
        DOM.processingCtx.drawImage(DOM.video, 0, 0, vw, vh);
        DOM.processingCtx.restore();

        /* Store captured data */
        state.capturedImageData = DOM.processingCtx.getImageData(0, 0, vw, vh);

        /* Use detected body bounds, or fall back to defaults */
        if (state.bodyBounds) {
            /* Mirror body bounds to match the mirrored capture */
            state.capturedBodyBounds = {
                top:    state.bodyBounds.top,
                bottom: state.bodyBounds.bottom,
                left:   vw - state.bodyBounds.right,
                right:  vw - state.bodyBounds.left,
            };
        } else {
            state.capturedBodyBounds = Guide.getDefaultBounds(vw, vh);
        }

        /* Save mirrored keypoints for persistent skeleton overlay */
        if (state.currentPose?.keypoints) {
            state.capturedKeypoints = state.currentPose.keypoints.map(kp => ({
                ...kp,
                x: vw - kp.x,  // Mirror X to match the mirrored capture
            }));
        } else {
            state.capturedKeypoints = null;
        }

        state.mode = 'captured';

        /* Visual flash feedback */
        UI.triggerFlash();

        /* Stop the camera — we have what we need */
        Camera.stop();

        /* Show the captured frame on the overlay canvas */
        DOM.overlayCanvas.width  = vw;
        DOM.overlayCanvas.height = vh;
        DOM.overlayCtx.putImageData(state.capturedImageData, 0, 0);

        /* Draw persistent skeleton on the captured frame */
        if (state.capturedKeypoints) {
            Guide.drawStaticSkeleton(DOM.overlayCtx, state.capturedKeypoints);
        }

        DOM.overlayCanvas.hidden = false;
        DOM.cameraPlaceholder.hidden = true;

        /* Enable Apply only if feet (ankles) were confirmed, or detector unavailable */
        const feetConfirmed = state.capturedKeypoints
            && state.capturedKeypoints[15]?.score >= CONFIG.detection.ankleMinScore
            && state.capturedKeypoints[16]?.score >= CONFIG.detection.ankleMinScore;

        if (feetConfirmed) {
            DOM.btnApply.disabled = false;
            UI.setStatus('success', 'Photo captured! Adjust heights and click Apply.');
        } else if (!state.detectorReady) {
            DOM.btnApply.disabled = false;
            UI.setStatus('warning',
                'Pose detection unavailable — body bounds estimated. Click Apply.');
        } else {
            DOM.btnApply.disabled = true;
            UI.setStatus('warning',
                'Feet not confirmed — step back so your full body is visible, then retake.');
        }
    },

    /**
     * Handle an uploaded image file.
     * Reads the file, draws it to the processing canvas, then
     * optionally runs pose detection on it.
     */
    handleUpload(file) {
        if (!file || !file.type.startsWith('image/')) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = async () => {
                /* Constrain dimensions for performance */
                let w = img.width, h = img.height;
                const maxDim = 800;
                if (Math.max(w, h) > maxDim) {
                    const s = maxDim / Math.max(w, h);
                    w = Math.round(w * s);
                    h = Math.round(h * s);
                }

                /* Draw to processing canvas */
                DOM.processingCanvas.width  = w;
                DOM.processingCanvas.height = h;
                DOM.processingCtx.drawImage(img, 0, 0, w, h);

                state.capturedImageData = DOM.processingCtx.getImageData(0, 0, w, h);

                /* Display on overlay */
                DOM.overlayCanvas.width  = w;
                DOM.overlayCanvas.height = h;
                DOM.overlayCtx.putImageData(state.capturedImageData, 0, 0);
                DOM.overlayCanvas.hidden = false;
                DOM.cameraPlaceholder.hidden = true;
                DOM.video.hidden = true;

                /* Stop camera if running */
                if (state.cameraActive) Camera.stop();

                state.mode = 'captured';
                UI.setStatus('loading', 'Analyzing photo…');

                /* Attempt pose detection on the uploaded image */
                if (state.detectorReady) {
                    try {
                        const poses = await state.detector.estimatePoses(DOM.processingCanvas);
                        if (poses.length > 0 && poses[0].keypoints) {
                            state.capturedBodyBounds =
                                Detector.computeBodyBounds(poses[0].keypoints, w, h);
                            Guide.drawPoseOverlay(DOM.overlayCtx, poses[0].keypoints, w, h);
                            UI.setStatus('success',
                                'Body detected! Adjust heights and click Apply.');
                        } else {
                            state.capturedBodyBounds = Guide.getDefaultBounds(w, h);
                            UI.setStatus('warning',
                                'No body detected — using estimated bounds. Click Apply.');
                        }
                    } catch {
                        state.capturedBodyBounds = Guide.getDefaultBounds(w, h);
                        UI.setStatus('warning',
                            'Detection failed — using estimated bounds. Click Apply.');
                    }
                } else {
                    state.capturedBodyBounds = Guide.getDefaultBounds(w, h);
                    UI.setStatus('success', 'Photo loaded! Adjust heights and click Apply.');
                }

                DOM.btnApply.disabled = false;
            };
            img.src = e.target.result;
        };
        reader.readAsDataURL(file);
    },
};


/* =================================================================
 * 2. POSE DETECTION MODULE
 *
 * Uses TensorFlow.js with the MoveNet SinglePose Lightning model
 * to detect 17 body keypoints in real time.
 * ================================================================= */
const Detector = {

    /**
     * Load the MoveNet model. Called once at startup.
     * Fails gracefully if TF.js or the model isn't available.
     */
    async init() {
        if (state.detectorReady || state.detectorLoading) return;
        state.detectorLoading = true;

        try {
            /* Guard: are the CDN scripts loaded? */
            if (typeof tf === 'undefined' || typeof poseDetection === 'undefined') {
                console.warn('TF.js / pose-detection not loaded — manual mode only');
                state.detectorLoading = false;
                return;
            }

            await tf.ready();
            console.log('TF.js backend:', tf.getBackend());

            state.detector = await poseDetection.createDetector(
                poseDetection.SupportedModels.MoveNet,
                { modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
            );

            state.detectorReady   = true;
            state.detectorLoading = false;
            console.log('✓ MoveNet SINGLEPOSE_LIGHTNING loaded');

        } catch (err) {
            console.error('Pose detector load failed:', err);
            state.detectorLoading = false;
        }
    },

    /**
     * Start the requestAnimationFrame detection + rendering loop.
     */
    startLoop() {
        const tick = async () => {
            if (!state.cameraActive) return;

            await Detector.detectFrame();
            Guide.render();

            state.animFrameId = requestAnimationFrame(tick);
        };
        tick();
    },

    /**
     * Run pose estimation on the current video frame.
     */
    async detectFrame() {
        if (!state.detectorReady || !state.cameraActive) return;

        try {
            const poses = await state.detector.estimatePoses(DOM.video);

            if (poses.length > 0 && poses[0].keypoints) {
                state.currentPose = poses[0];
                state.bodyBounds  = Detector.computeBodyBounds(
                    poses[0].keypoints,
                    DOM.video.videoWidth,
                    DOM.video.videoHeight
                );
            } else {
                state.currentPose = null;
                state.bodyBounds  = null;
            }
        } catch {
            /* Occasional detection errors during rapid movement — ignore */
        }
    },

    /**
     * Compute an axis-aligned bounding box around the detected body.
     * Adds padding above the head and below the ankles to approximate
     * the true head-top and toe-bottom.
     *
     * @param {Array}  keypoints   Array of {x, y, score, name}
     * @param {number} canvasW     Canvas / video pixel width
     * @param {number} canvasH     Canvas / video pixel height
     * @returns {{top, bottom, left, right}|null}
     */
    computeBodyBounds(keypoints, canvasW, canvasH) {
        let minY = canvasH, maxY = 0;
        let minX = canvasW, maxX = 0;
        let count = 0;

        for (const kp of keypoints) {
            if (kp.score >= CONFIG.detection.minScore) {
                minY = Math.min(minY, kp.y);
                maxY = Math.max(maxY, kp.y);
                minX = Math.min(minX, kp.x);
                maxX = Math.max(maxX, kp.x);
                count++;
            }
        }

        if (count < 4) return null;

        /* Padding to account for head crown & toes (beyond keypoints) */
        const bodyH     = maxY - minY;
        const headPad   = bodyH * 0.10;
        const footPad   = bodyH * 0.06;
        const sidePad   = (maxX - minX) * 0.10;

        return {
            top:    Math.max(0, minY - headPad),
            bottom: Math.min(canvasH, maxY + footPad),
            left:   Math.max(0, minX - sidePad),
            right:  Math.min(canvasW, maxX + sidePad),
        };
    },

    /**
     * Check whether all required keypoints are detected with
     * sufficient confidence.  Both ankles must additionally meet
     * the stricter ankleMinScore threshold to confirm feet are visible.
     */
    hasFullBody(keypoints) {
        /* All required keypoints must meet the base threshold */
        const baseOk = CONFIG.detection.requiredIndices.every(
            i => keypoints[i] && keypoints[i].score >= CONFIG.detection.minScore
        );
        if (!baseOk) return false;

        /* Both ankles must exceed the stricter ankle threshold */
        const lAnkle = keypoints[15];
        const rAnkle = keypoints[16];
        return lAnkle.score >= CONFIG.detection.ankleMinScore
            && rAnkle.score >= CONFIG.detection.ankleMinScore;
    },
};


/* =================================================================
 * 3. GUIDE & OVERLAY MODULE
 *
 * Draws the silhouette body-frame overlay on the canvas, visualises
 * the detected skeleton, checks alignment, and triggers auto-capture.
 * ================================================================= */
const Guide = {

    /* ── Geometry helpers ─────────────────────────────────────── */

    /** Calculate the guide rectangle in canvas pixel coordinates. */
    getGuideRect(w, h) {
        const gw = w * CONFIG.guide.widthFraction;
        const gh = h * (1 - CONFIG.guide.topMargin - CONFIG.guide.bottomMargin);
        return {
            x:      (w - gw) / 2,
            y:      h * CONFIG.guide.topMargin,
            width:  gw,
            height: gh,
        };
    },

    /** Fallback bounds when pose detection is unavailable. */
    getDefaultBounds(w, h) {
        return { top: h * 0.08, bottom: h * 0.95, left: w * 0.20, right: w * 0.80 };
    },

    /* ── Alignment checking ───────────────────────────────────── */

    /**
     * Returns true if the detected body bounding box fits
     * entirely inside the silhouette guide rectangle.
     */
    checkAlignment(bounds, canvasW, canvasH) {
        if (!bounds) return false;

        const g      = Guide.getGuideRect(canvasW, canvasH);
        const margin = 18;  // px tolerance

        /* Safety floor: feet must be ≥ N px above canvas bottom
           so the scaler has enough "floor" pixels to work with */
        if (bounds.bottom > canvasH - CONFIG.detection.safetyFloorPx) return false;

        return (
            bounds.top    >= g.y - margin &&
            bounds.bottom <= g.y + g.height + margin &&
            bounds.left   >= g.x - margin &&
            bounds.right  <= g.x + g.width + margin
        );
    },

    /* ── Rendering ────────────────────────────────────────────── */

    /**
     * Main render call — invoked every animation frame while the
     * camera is active. Draws only the skeleton overlay (no silhouette
     * or dark guide mask — clean AR look).
     */
    render() {
        if (!state.cameraActive) return;

        const ctx = DOM.overlayCtx;
        const w   = DOM.overlayCanvas.width;
        const h   = DOM.overlayCanvas.height;

        ctx.clearRect(0, 0, w, h);

        /*
         * Mirror the overlay context so drawings align with the
         * CSS-mirrored video feed (selfie view).
         */
        ctx.save();
        ctx.translate(w, 0);
        ctx.scale(-1, 1);

        /* Determine alignment + granular body-part visibility */
        let aligned  = false;
        let hasHead  = false;
        let hasFeet  = false;

        if (state.currentPose?.keypoints) {
            const kps = state.currentPose.keypoints;

            hasHead = kps[0] && kps[0].score >= CONFIG.detection.minScore;
            hasFeet = kps[15] && kps[15].score >= CONFIG.detection.ankleMinScore
                   && kps[16] && kps[16].score >= CONFIG.detection.ankleMinScore;

            aligned = Detector.hasFullBody(kps)
                   && Guide.checkAlignment(state.bodyBounds, w, h);

            Guide.drawSkeleton(ctx, kps);
        }

        ctx.restore();

        /* Handle alignment state machine (with stability buffer) */
        Guide.handleAlignment(aligned, hasHead, hasFeet);
    },

    /**
     * Draw a stylised human-body silhouette inside the guide rect.
     * Uses proportional coordinates for a recognisable outline.
     */
    drawSilhouette(ctx, guide, aligned) {
        const cx  = guide.x + guide.width / 2;
        const top = guide.y;
        const w   = guide.width;
        const h   = guide.height;

        const color = aligned ? CONFIG.colors.guideAligned : CONFIG.colors.guideDefault;

        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth   = 2;
        ctx.setLineDash([8, 5]);
        ctx.shadowColor = color;
        ctx.shadowBlur  = aligned ? 22 : 12;

        /* ── Head (ellipse) ─────────────────────────────────── */
        const headR  = w * 0.10;
        const headCY = top + h * 0.055;
        ctx.beginPath();
        ctx.ellipse(cx, headCY, headR * 0.85, headR, 0, 0, Math.PI * 2);
        ctx.stroke();

        /* ── Body contour ───────────────────────────────────── */
        // Vertical landmark positions (fraction of guide height)
        const neckY   = headCY + headR + h * 0.008;
        const shouldY = top + h * 0.165;
        const chestY  = top + h * 0.27;
        const waistY  = top + h * 0.39;
        const hipY    = top + h * 0.47;
        const crchY   = top + h * 0.52;
        const kneeY   = top + h * 0.72;
        const ankleY  = top + h * 0.92;
        const footY   = top + h * 0.97;

        // Half-widths from centre
        const neckHW   = w * 0.055;
        const shouldHW = w * 0.235;
        const chestHW  = w * 0.195;
        const waistHW  = w * 0.155;
        const hipHW    = w * 0.205;
        const thighHW  = w * 0.115;
        const kneeHW   = w * 0.09;
        const calfHW   = w * 0.065;
        const ankleHW  = w * 0.055;
        const footHW   = w * 0.078;
        const gapHW    = w * 0.022;

        ctx.beginPath();

        /* Left side — top to bottom */
        ctx.moveTo(cx - neckHW, neckY);
        ctx.quadraticCurveTo(cx - shouldHW - w * 0.02, neckY, cx - shouldHW, shouldY);
        ctx.lineTo(cx - chestHW, chestY);
        ctx.lineTo(cx - waistHW, waistY);
        ctx.quadraticCurveTo(cx - hipHW, (waistY + hipY) / 2, cx - hipHW, hipY);
        ctx.lineTo(cx - thighHW, crchY);
        ctx.lineTo(cx - kneeHW,  kneeY);
        ctx.lineTo(cx - calfHW,  ankleY);
        ctx.lineTo(cx - footHW,  footY);

        /* Across the bottom (left foot → right foot) */
        ctx.lineTo(cx - gapHW, footY);
        ctx.lineTo(cx - gapHW, crchY);
        ctx.quadraticCurveTo(cx, crchY + h * 0.012, cx + gapHW, crchY);
        ctx.lineTo(cx + gapHW, footY);
        ctx.lineTo(cx + footHW, footY);

        /* Right side — bottom to top */
        ctx.lineTo(cx + calfHW,  ankleY);
        ctx.lineTo(cx + kneeHW,  kneeY);
        ctx.lineTo(cx + thighHW, crchY);
        ctx.lineTo(cx + hipHW,   hipY);
        ctx.quadraticCurveTo(cx + hipHW, (waistY + hipY) / 2, cx + waistHW, waistY);
        ctx.lineTo(cx + chestHW, chestY);
        ctx.lineTo(cx + shouldHW, shouldY);
        ctx.quadraticCurveTo(cx + shouldHW + w * 0.02, neckY, cx + neckHW, neckY);

        ctx.closePath();
        ctx.stroke();
        ctx.restore();
    },

    /**
     * Draw skeleton lines and keypoint dots for the detected pose.
     */
    drawSkeleton(ctx, keypoints) {
        const minScore = CONFIG.detection.minScore;

        ctx.save();

        /* Keypoint dots */
        ctx.fillStyle = CONFIG.colors.keypoint;
        for (const kp of keypoints) {
            if (kp.score >= minScore) {
                ctx.beginPath();
                ctx.arc(kp.x, kp.y, 4, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        /* Skeleton edges (MoveNet standard connections) */
        const edges = [
            [0,1],[0,2],[1,3],[2,4],       // face
            [5,6],                          // shoulders
            [5,7],[7,9],                    // left arm
            [6,8],[8,10],                   // right arm
            [5,11],[6,12],                  // torso sides
            [11,12],                        // hips
            [11,13],[13,15],                // left leg
            [12,14],[14,16],                // right leg
        ];

        ctx.strokeStyle = CONFIG.colors.skeleton;
        ctx.lineWidth   = 2;

        for (const [i, j] of edges) {
            const a = keypoints[i], b = keypoints[j];
            if (a.score >= minScore && b.score >= minScore) {
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.stroke();
            }
        }

        ctx.restore();
    },

    /**
     * Draw pose keypoints on a static image (used for uploaded photos).
     * Re-draws the captured image first, then overlays keypoints.
     */
    drawPoseOverlay(ctx, keypoints, w, h) {
        /* Re-draw captured image as base */
        if (state.capturedImageData) {
            ctx.putImageData(state.capturedImageData, 0, 0);
        }
        Guide.drawSkeleton(ctx, keypoints);
    },

    /**
     * Draw a high-contrast skeleton overlay on a captured (static) image.
     * Keypoints should already be in the mirrored coordinate space.
     * Uses bright neon colours with a glow for clear visibility.
     */
    drawStaticSkeleton(ctx, keypoints) {
        const minScore = CONFIG.detection.minScore;

        ctx.save();

        /* ── Keypoint dots — neon cyan with glow ──────────────── */
        ctx.fillStyle   = '#00ffdd';
        ctx.shadowColor = '#00ffdd';
        ctx.shadowBlur  = 12;

        for (const kp of keypoints) {
            if (kp.score >= minScore) {
                ctx.beginPath();
                ctx.arc(kp.x, kp.y, 5, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        /* ── Skeleton edges — bright cyan with glow ───────────── */
        const edges = [
            [0,1],[0,2],[1,3],[2,4],       // face
            [5,6],                          // shoulders
            [5,7],[7,9],                    // left arm
            [6,8],[8,10],                   // right arm
            [5,11],[6,12],                  // torso sides
            [11,12],                        // hips
            [11,13],[13,15],               // left leg
            [12,14],[14,16],               // right leg
        ];

        ctx.strokeStyle = '#00d4ff';
        ctx.shadowColor = '#00d4ff';
        ctx.shadowBlur  = 10;
        ctx.lineWidth   = 2.5;

        for (const [i, j] of edges) {
            const a = keypoints[i], b = keypoints[j];
            if (a.score >= minScore && b.score >= minScore) {
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.stroke();
            }
        }

        ctx.restore();
    },

    /* ── Auto-capture state machine ───────────────────────────── */

    /**
     * Instant auto-capture: when the body is fully detected and
     * aligned inside the guide bounds, capture immediately (no
     * countdown). A guard flag prevents re-capture.
     */
    handleAlignment(aligned, hasHead, hasFeet) {
        /* Nothing detected — hide indicator and reset */
        if (!hasHead) {
            if (state.isAligned) {
                state.isAligned          = false;
                state.stableAlignedSince = null;
            }
            DOM.alignmentIndicator.classList.add('hidden');
            return;
        }

        /* Head visible but feet NOT → specific step-back warning */
        if (!hasFeet && !state.autoCaptured) {
            state.isAligned          = false;
            state.stableAlignedSince = null;
            DOM.alignmentIndicator.classList.remove('hidden');
            DOM.alignmentIndicator.className = 'alignment-indicator feet-warning';
            DOM.alignmentText.textContent    = 'Step back — Feet not detected';
            return;
        }

        /* Both head & feet detected — normal alignment flow */
        if (aligned && !state.isAligned) {
            /* Transition → aligned: begin stability timer */
            state.isAligned          = true;
            state.stableAlignedSince = Date.now();
            UI.showAlignment(true, 'Hold still…');
        } else if (!aligned) {
            /* Not aligned (or lost alignment) */
            if (state.isAligned) state.stableAlignedSince = null;
            state.isAligned = false;
            UI.showAlignment(false, 'Position your full body in view');
        }

        /* 500 ms stability lock before auto-capture fires */
        if (state.isAligned && state.stableAlignedSince
            && !state.autoCaptured && state.cameraActive) {
            if (Date.now() - state.stableAlignedSince >= CONFIG.autoCapture.stabilityDuration) {
                state.autoCaptured = true;
                Camera.captureFrame();
            }
        }
    },
};


/* =================================================================
 * 4. SCALING MODULE
 *
 * Applies the height transformation to the captured image.
 *
 * Strategy — Three-Band Vertical Scaling:
 *   ┌──────────────┐   ┌──────────────┐
 *   │  Top BG      │   │  Top BG      │  (unchanged)
 *   ├──────────────┤   ├──────────────┤
 *   │              │   │              │
 *   │  Body region │   │  Body region │  (vertically scaled)
 *   │              │   │              │
 *   │              │   │              │
 *   ├──────────────┤   │              │
 *   │  Bottom BG   │   ├──────────────┤
 *   └──────────────┘   │  Bottom BG   │  (shifted down, unchanged)
 *                       └──────────────┘
 *
 * - Width is preserved (no horizontal distortion).
 * - Only the body band is scaled vertically.
 * - Top/bottom background bands are repositioned.
 * ================================================================= */
const Scaler = {

    /* ── Animation configuration ─────────────────────────────── */
    ANIM_DURATION_MS: 1500,  // Total animation duration (ms)

    /**
     * Calculate the scale factor from the UI inputs.
     * scaleFactor = targetHeight / currentHeight
     *
     * @returns {number|null}  The scale factor, or null if invalid.
     */
    getScaleFactor() {
        const current = parseFloat(DOM.currentHeight.value);
        const target  = parseFloat(DOM.targetHeight.value);

        if (!current || !target || current <= 0 || target <= 0) return null;
        return target / current;
    },

    /**
     * Render one frame of the three-band vertical scaling at a given
     * intermediate scale factor.  "Foot-anchored" means the bottom
     * of the body stays in place and the extra height grows upward.
     *
     * @param {CanvasRenderingContext2D} ctx   Target canvas 2D context
     * @param {HTMLCanvasElement} srcCanvas     Source image canvas
     * @param {Object}  bodyBounds  {top, bottom, left, right} px
     * @param {number}  scaleFactor Current frame's scale (1.0 → final)
     */
    renderFrame(ctx, srcCanvas, bodyBounds, scaleFactor) {
        const srcW = srcCanvas.width;
        const srcH = srcCanvas.height;

        const bodyTop    = Math.round(bodyBounds.top);
        const bodyBottom = Math.round(bodyBounds.bottom);
        const bodyHeight = bodyBottom - bodyTop;
        const newBodyH   = Math.round(bodyHeight * scaleFactor);
        const heightDiff = newBodyH - bodyHeight;

        /* Resize the target canvas to fit the new total height */
        const totalH = srcH + heightDiff;
        ctx.canvas.width  = srcW;
        ctx.canvas.height = totalH;

        ctx.clearRect(0, 0, srcW, totalH);

        /*
         * FOOT-ANCHORED scaling:
         * The body's bottom edge (feet) stays at the same distance
         * from the image bottom.  Extra height is added above the
         * body, pushing the top-background upward.
         *
         * Band 1 — Top background: shifted up by heightDiff so that
         *          the feet position is preserved.
         */
        const topBgDstY = bodyTop - heightDiff;
        if (bodyTop > 0) {
            ctx.drawImage(srcCanvas,
                0, 0, srcW, bodyTop,                // source
                0, topBgDstY, srcW, bodyTop          // destination (shifted up)
            );
        }

        /*
         * Band 2 — Body region: vertically scaled.
         * Starts right after the (shifted) top background, height = newBodyH.
         * Feet land exactly at bodyBottom (same absolute position in output).
         */
        const bodyDstY = bodyTop;  // top of the body band in the source = same pixel
        ctx.drawImage(srcCanvas,
            0, bodyTop,  srcW, bodyHeight,           // source
            0, bodyDstY, srcW, newBodyH              // destination (stretched)
        );

        /*
         * Band 3 — Bottom background: stays at the original Y offset
         * from the body bottom, effectively unchanged.
         */
        const bottomH = srcH - bodyBottom;
        if (bottomH > 0) {
            ctx.drawImage(srcCanvas,
                0, bodyBottom, srcW, bottomH,                    // source
                0, bodyDstY + newBodyH, srcW, bottomH            // destination
            );
        }
    },

    /**
     * Cancel any running growth animation cleanly.
     */
    cancelAnimation() {
        if (state.animScaleRAF) {
            cancelAnimationFrame(state.animScaleRAF);
            state.animScaleRAF = null;
        }
        state.animRunning  = false;
        state.animSrcCanvas = null;
    },

    /**
     * Animate the height transformation from scale 1.0 → targetScale.
     * Renders every frame onto the overlay-canvas (in-place AR view)
     * and updates the in-camera HUD with the current height value.
     *
     * @param {number} targetScale   Final scale factor (target/current)
     */
    animateTransformation(targetScale) {
        /* Allow canvas to scale down via object-fit: contain during growth */
        DOM.cameraWrapper.classList.add('transforming');

        const imageData  = state.capturedImageData;
        const bodyBounds = state.capturedBodyBounds;
        const srcW       = imageData.width;
        const srcH       = imageData.height;

        /* Build a reusable source canvas (created once, reused every frame) */
        const srcCanvas  = document.createElement('canvas');
        srcCanvas.width  = srcW;
        srcCanvas.height = srcH;
        srcCanvas.getContext('2d').putImageData(imageData, 0, 0);
        state.animSrcCanvas = srcCanvas;

        /* Render target: the overlay-canvas visible in the camera area */
        const ctx = DOM.overlayCtx;

        const startTime   = performance.now();
        const duration    = Scaler.ANIM_DURATION_MS;
        const currentCm   = parseFloat(DOM.currentHeight.value);
        state.animRunning = true;

        /* Show the HUD */
        DOM.heightHud.classList.remove('hidden');

        /**
         * Ease-out cubic: fast start, smooth deceleration.
         */
        const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);

        const tick = (now) => {
            if (!state.animRunning) return;  // cancelled

            const elapsed  = now - startTime;
            const rawT     = Math.min(elapsed / duration, 1);
            const easedT   = easeOutCubic(rawT);

            /* Interpolate scale: 1.0 → targetScale */
            const currentScale = 1 + (targetScale - 1) * easedT;

            /* Render this frame onto overlay-canvas */
            Scaler.renderFrame(ctx, srcCanvas, bodyBounds, currentScale);

            /* Update HUD */
            const displayH = (currentCm * currentScale).toFixed(1);
            DOM.hudHeightValue.textContent = `${displayH} cm`;
            DOM.hudProgressBar.style.width = `${rawT * 100}%`;

            if (rawT < 1) {
                state.animScaleRAF = requestAnimationFrame(tick);
            } else {
                /* Animation complete — final exact frame */
                Scaler.renderFrame(ctx, srcCanvas, bodyBounds, targetScale);
                DOM.hudHeightValue.textContent = `${DOM.targetHeight.value} cm`;
                DOM.hudProgressBar.style.width = '100%';

                state.animRunning   = false;
                state.animScaleRAF  = null;
                state.animSrcCanvas = null;
                state.mode          = 'transformed';

                /* Show post-transform panel in sidebar */
                const cH = DOM.currentHeight.value;
                const tH = DOM.targetHeight.value;
                DOM.transformInfoLabel.textContent =
                    `${cH} → ${tH} cm (×${targetScale.toFixed(3)})`;
                DOM.postTransformPanel.classList.remove('hidden');

                UI.setStatus('success',
                    `Transformation complete! Scale factor: ×${targetScale.toFixed(3)}`);
            }
        };

        state.animScaleRAF = requestAnimationFrame(tick);
    },

    /**
     * Execute the full transformation pipeline:
     * validate → play sound → start animated scaling on overlay-canvas.
     */
    execute() {
        if (!state.capturedImageData) {
            UI.setStatus('error', 'No image captured. Take a photo first.');
            return;
        }

        const scaleFactor = Scaler.getScaleFactor();
        if (scaleFactor === null) {
            UI.setStatus('error', 'Please enter valid height values.');
            return;
        }

        if (Math.abs(scaleFactor - 1) < 0.001) {
            UI.setStatus('warning', 'Current and target heights are the same.');
            return;
        }

        /* Cancel any existing animation before starting a new one */
        Scaler.cancelAnimation();

        UI.setStatus('active', 'Animating height transformation…');

        /* Play growth sound effect */
        if (DOM.growthSound) {
            DOM.growthSound.currentTime = 0;
            DOM.growthSound.play().catch(() => {/* autoplay blocked — fine */});
        }

        /* Start the smooth growth animation on the next frame */
        requestAnimationFrame(() => {
            Scaler.animateTransformation(scaleFactor);
        });
    },
};


/* =================================================================
 * 5. UI MODULE
 *
 * All DOM manipulation, event wiring, visual feedback, and state
 * transitions live here.
 * ================================================================= */
const UI = {

    /* ── Event listeners ──────────────────────────────────────── */

    setupEventListeners() {
        /* Start / stop camera */
        DOM.btnStartCamera.addEventListener('click', () => {
            state.cameraActive ? Camera.stop() : Camera.start();
        });

        /* Manual capture */
        DOM.btnCapture.addEventListener('click', () => {
            if (state.cameraActive) Camera.captureFrame();
        });

        /* File upload */
        DOM.fileUpload.addEventListener('change', (e) => {
            if (e.target.files?.[0]) Camera.handleUpload(e.target.files[0]);
        });

        /* Apply transformation */
        DOM.btnApply.addEventListener('click', () => Scaler.execute());

        /* Reset */
        DOM.btnReset.addEventListener('click', () => UI.reset());

        /* Download */
        DOM.btnDownload.addEventListener('click', () => UI.downloadResult());

        /* New transformation */
        DOM.btnNew.addEventListener('click', () => UI.reset());

        /* Live scale-factor preview as user types heights */
        const updateLiveScale = () => {
            const c = parseFloat(DOM.currentHeight.value);
            const t = parseFloat(DOM.targetHeight.value);
            if (c > 0 && t > 0) {
                DOM.liveScale.textContent = `×${(t / c).toFixed(3)}`;
            } else {
                DOM.liveScale.textContent = '—';
            }
        };
        DOM.currentHeight.addEventListener('input', updateLiveScale);
        DOM.targetHeight.addEventListener('input', updateLiveScale);
        updateLiveScale();

        /* Height input clamping */
        [DOM.currentHeight, DOM.targetHeight].forEach(input => {
            input.addEventListener('change', () => {
                let v = parseFloat(input.value);
                if (isNaN(v)) return;
                v = Math.max(CONFIG.height.min, Math.min(CONFIG.height.max, v));
                input.value = v;
                updateLiveScale();
            });
        });
    },

    /* ── Status indicator ─────────────────────────────────────── */

    setStatus(type, message) {
        DOM.statusText.textContent   = message;
        DOM.statusDot.className      = `status-dot status-${type}`;
    },

    /* ── Alignment feedback ───────────────────────────────────── */

    showAlignment(aligned, text) {
        DOM.alignmentIndicator.classList.remove('hidden');
        DOM.alignmentIndicator.className =
            `alignment-indicator ${aligned ? 'aligned' : 'not-aligned'}`;
        DOM.alignmentText.textContent = text;
    },

    /* ── Flash effect ─────────────────────────────────────────── */

    triggerFlash() {
        DOM.flashOverlay.classList.add('flash-active');
        setTimeout(() => DOM.flashOverlay.classList.remove('flash-active'), 500);
    },

    /* ── Results display ──────────────────────────────────────── */

    /*
     * showResults() and showResultsAnimated() are no longer needed —
     * the transformation now renders in-place on the overlay-canvas.
     */

    /* ── Download ─────────────────────────────────────────────── */

    downloadResult() {
        const a    = document.createElement('a');
        a.download = `iwannabetall-${DOM.targetHeight.value}cm.png`;
        a.href     = DOM.overlayCanvas.toDataURL('image/png');
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    },

    /* ── Full reset ───────────────────────────────────────────── */

    reset() {
        /* Cancel any running height-growth animation */
        Scaler.cancelAnimation();

        if (state.cameraActive) Camera.stop();

        /* Clear state */
        state.currentPose        = null;
        state.bodyBounds         = null;
        state.capturedImageData  = null;
        state.capturedBodyBounds = null;
        state.capturedKeypoints  = null;
        state.isAligned          = false;
        state.alignedSince       = null;
        state.stableAlignedSince = null;
        state.countdownActive    = false;
        state.autoCaptured       = false;
        state.mode               = 'idle';

        /* Reset UI elements */
        DOM.cameraWrapper.classList.remove('transforming');
        DOM.overlayCanvas.hidden = true;
        DOM.cameraPlaceholder.hidden = false;
        DOM.video.hidden = true;
        DOM.alignmentIndicator.classList.add('hidden');
        DOM.heightHud.classList.add('hidden');
        DOM.postTransformPanel.classList.add('hidden');
        DOM.btnApply.disabled   = true;
        DOM.btnCapture.disabled = true;
        DOM.fileUpload.value    = '';

        DOM.overlayCtx.clearRect(
            0, 0, DOM.overlayCanvas.width, DOM.overlayCanvas.height
        );

        /* Stop any playing sound */
        if (DOM.growthSound) {
            DOM.growthSound.pause();
            DOM.growthSound.currentTime = 0;
        }

        UI.setStatus('idle', 'Ready — Start camera or upload a photo');
    },
};


/* =================================================================
 * INITIALISATION
 *
 * Called once when the DOM is ready. Caches references, wires events,
 * and begins loading the pose-detection model in the background.
 * ================================================================= */
async function init() {
    cacheDOMRefs();
    UI.setupEventListeners();

    UI.setStatus('loading', 'Loading pose detection model…');

    /* Load MoveNet in the background — doesn't block the UI */
    await Detector.init();

    if (state.detectorReady) {
        UI.setStatus('idle', 'Ready — Start camera or upload a photo');
    } else {
        UI.setStatus('warning',
            'Pose detection unavailable — you can still upload & transform manually');
    }
}

document.addEventListener('DOMContentLoaded', init);
