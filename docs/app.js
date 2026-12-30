// SkyStrike gallery, film chapters and interactive project index.
(() => {
  'use strict';

  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let REDUCED_MOTION = motion.matches;
  let playRecordings = !motion.matches;
  motion.addEventListener('change', () => {
    REDUCED_MOTION = motion.matches;
    playRecordings = !motion.matches;
  });

  function hexToRgb(hex) {
    const clean = String(hex || '#FF6A1A').replace('#', '').trim();
    const full = clean.length === 3
      ? clean.split('').map((c) => c + c).join('')
      : clean.padEnd(6, '0').slice(0, 6);
    const num = parseInt(full, 16);
    if (Number.isNaN(num)) return [255, 106, 26];
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }

  function clamp(v, min, max) {
    return v < min ? min : (v > max ? max : v);
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / (edge1 - edge0 || 1), 0, 1);
    return t * t * (3 - 2 * t);
  }

  const MODULES = [
    // Workspace Crates (6)
    {
      id: 'skystrike-ui',
      name: 'skystrike-ui',
      category: 'Rust Crates',
      color: '#FF6A1A',
      useRealLogo: true,
      preview: 'assets/demo-sidebar-highlight.gif',
      meta: 'Cross-platform Studio HUD · Rust and egui',
      summary: 'The floating bar, paged replies, and six cursor styles.',
      headline: 'Keep the window you’re working in active.',
      about: 'The click-through overlay draws highlights, arrows, and numbered targets over the desktop. Drag the bar to another display or double-click its handle to reset it.',
      specs: { Workspace: 'egui (Spotify dark + Strike Orange)', Overlay: 'tiny-skia & native HAL', Platforms: 'Windows x64 · Linux x64 · macOS arm64', License: 'MIT' },
      features: [
        { title: 'Paged replies', text: 'Use the page control to read longer answers.' },
      ],
    },
    {
      id: 'skystrike-core',
      name: 'skystrike-core',
      category: 'Rust Crates',
      color: '#F59E0B',
      preview: 'assets/skystrike-hud-dark.png',
      meta: 'Command processing',
      summary: 'Local shortcuts, numbered controls, and task interruption.',
      headline: 'Scroll, open an app, or change the volume locally.',
      about: 'The command parser handles common requests without calling a model. More complex requests use a sequence of actions checked against the current mode and target.',
      specs: { Commands: 'Instant only', Targets: 'Windows UI Automation', Interruption: 'Voice or keyboard', Preview: 'Dry-Run' },
      features: [
        { title: 'Continuous scrolling', text: 'Try “Scroll down slowly” and say “Stop” when you reach your place.' },
      ],
    },
    {
      id: 'skystrike-win',
      name: 'skystrike-win',
      category: 'Rust Crates',
      color: '#38BDF8',
      preview: 'assets/demo-paint-dog.gif',
      meta: 'Windows integration',
      summary: 'Screen capture, UI Automation, input, and emergency stops.',
      headline: 'Find the right control across multiple displays.',
      about: 'The Windows library captures the desktop, masks detected password fields, and uses a separate process to read control names. It also handles keyboard and mouse input in Drive.',
      specs: { Capture: 'DXGI', Scaling: 'Per-monitor DPI', Worker: 'Isolated UI Automation', Stop: 'Esc twice' },
      features: [
        { title: 'Windows Paint time-lapse', text: 'The recording shows SkyStrike resizing a canvas, drawing outlines, and filling them with color.' },
      ],
    },
    {
      id: 'skystrike-voice',
      name: 'skystrike-voice',
      category: 'Rust Crates',
      color: '#8B5CF6',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Voice input and replies',
      summary: 'Offline transcription, voice activity detection, and spoken replies.',
      headline: 'Talk to SkyStrike with an on-device speech engine.',
      about: 'Choose Parakeet V3 or Moonshine Base for local transcription. Voice activity detection helps the app decide when a spoken request is complete.',
      specs: { Recognition: 'Parakeet V3 or Moonshine', Detection: 'Silero VAD', Replies: 'KittenTTS or Windows voices', Acceleration: 'DirectML or CPU' },
      features: [
        { title: 'Voice setup', text: 'The local pack is downloaded after approval and checked against its expected SHA-256 digest.' },
      ],
    },
    {
      id: 'skystrike-providers',
      name: 'skystrike-providers',
      category: 'Rust Crates',
      color: '#06B6D4',
      preview: 'assets/skystrike-hud-switcher.png',
      meta: 'Model connections',
      summary: 'Provider discovery, credentials, and cloud sharing controls.',
      headline: 'Choose a model for each task.',
      about: 'Connect a local server or use a supported CLI account or API key. Approved cloud destinations can receive the prompt and visible window context. Manage permissions in Settings → AI & Providers.',
      specs: { Local: 'Ollama, LM Studio, vLLM', Cloud: 'Codex, Claude, Gemini CLIs', Secrets: 'Windows Credential Manager', Consent: 'Explicit per-provider opt-in' },
      features: [
        { title: 'Model checks', text: 'Use Test to check the connection. Availability and support for desktop actions depend on the model and account.' },
      ],
    },
    {
      id: 'skyproto',
      name: 'skyproto',
      category: 'Rust Crates',
      color: '#10B981',
      preview: 'assets/skystrike-hud-compact.png',
      meta: 'Communication between processes',
      summary: 'Binary messages, shared memory, and network transports.',
      headline: 'Move commands and screen updates between components.',
      about: 'Skyproto defines how SkyStrike encodes messages and changes to the Windows accessibility tree. It supports shared memory and named pipes on the same machine.',
      specs: { Local: 'Shared memory or named pipes', Network: 'QUIC, WebRTC, WebSocket', Updates: 'UI Automation deltas', Format: 'Binary frames' },
      features: [
        { title: 'Compact view', text: 'The screenshot shows the companion in a smaller window.' },
      ],
    },

    // Six Liquid-Glass Cursors (6)
    {
      id: 'cursor-orbital',
      name: 'Orbital Badge',
      category: 'Cursors',
      color: '#FF6A1A',
      useRealLogo: true,
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Cursor style',
      summary: 'An orange badge with a fine orbit around its edge.',
      headline: 'Orbital Badge',
      about: 'Choose Orbital Badge in Settings → Voice & Models under Appearance · Cursor Style.',
      specs: { Style: 'Orbital Badge', Options: 'Six cursor styles' },
      features: [
        { title: 'Appearance', text: 'Choose Dark, Light, or System for the companion window.' },
      ],
    },
    {
      id: 'cursor-og',
      name: 'OG Drop',
      category: 'Cursors',
      color: '#FB923C',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Cursor style',
      summary: 'A simple droplet with a bright rim.',
      headline: 'OG Drop',
      about: 'Choose OG Drop in Settings → Voice & Models under Appearance · Cursor Style.',
      specs: { Style: 'OG Drop', Options: 'Six cursor styles' },
      features: [
        { title: 'Appearance', text: 'Choose Dark, Light, or System for the companion window.' },
      ],
    },
    {
      id: 'cursor-pin',
      name: 'Badge Pin',
      category: 'Cursors',
      color: '#F43F5E',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Cursor style',
      summary: 'A narrow pointer for small controls.',
      headline: 'Badge Pin',
      about: 'Choose Badge Pin in Settings → Voice & Models under Appearance · Cursor Style.',
      specs: { Style: 'Badge Pin', Options: 'Six cursor styles' },
      features: [
        { title: 'Appearance', text: 'Choose Dark, Light, or System for the companion window.' },
      ],
    },
    {
      id: 'cursor-shield',
      name: 'Shield Crest',
      category: 'Cursors',
      color: '#3B82F6',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Cursor style',
      summary: 'A broad crest with a pointed base.',
      headline: 'Shield Crest',
      about: 'Choose Shield Crest in Settings → Voice & Models under Appearance · Cursor Style.',
      specs: { Style: 'Shield Crest', Options: 'Six cursor styles' },
      features: [
        { title: 'Appearance', text: 'Choose Dark, Light, or System for the companion window.' },
      ],
    },
    {
      id: 'cursor-aero',
      name: 'Aero Gem',
      category: 'Cursors',
      color: '#0EA5E9',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Cursor style',
      summary: 'An angular shape with a swept tip.',
      headline: 'Aero Gem',
      about: 'Choose Aero Gem in Settings → Voice & Models under Appearance · Cursor Style.',
      specs: { Style: 'Aero Gem', Options: 'Six cursor styles' },
      features: [
        { title: 'Appearance', text: 'Choose Dark, Light, or System for the companion window.' },
      ],
    },
    {
      id: 'cursor-comet',
      name: 'Comet Core',
      category: 'Cursors',
      color: '#A855F7',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Cursor style',
      summary: 'A bright core with a tapered tail.',
      headline: 'Comet Core',
      about: 'Choose Comet Core in Settings → Voice & Models under Appearance · Cursor Style.',
      specs: { Style: 'Comet Core', Options: 'Six cursor styles' },
      features: [
        { title: 'Appearance', text: 'Choose Dark, Light, or System for the companion window.' },
      ],
    },

    // Voice, AI & Safety Systems (6)
    {
      id: 'parakeet-v3',
      name: 'Parakeet V3',
      category: 'Voice, AI & Safety',
      color: '#14B8A6',
      preview: 'assets/skystrike-hud-onboarding.png',
      meta: 'Offline speech recognition',
      summary: 'Transcribe speech on the PC using DirectML or the CPU.',
      headline: 'Speak after installing the local voice pack.',
      about: 'Choose Enable local voice to install Parakeet V3. Type commands while the files download and use the microphone test to check the selected input.',
      specs: { Engine: 'Parakeet V3 INT8', Runtime: 'ONNX', Audio: 'On-device transcription', Alternative: 'Moonshine Base' },
      features: [
        { title: 'Transcription time', text: 'The value in Settings reports the last transcription on that machine.' },
      ],
    },
    {
      id: 'kittentts',
      name: 'KittenTTS',
      category: 'Voice, AI & Safety',
      color: '#EC4899',
      preview: 'assets/skystrike-hud-dark.png',
      meta: 'Local speech synthesis',
      summary: 'Read short answers aloud on your device.',
      headline: 'Hear a reply while you work.',
      about: 'KittenTTS can speak desktop guidance locally. Use the speaker control to choose a voice or mute spoken replies.',
      specs: { Synthesis: 'KittenTTS-2 Nano Local', Fallback: 'Windows SAPI voices', Interrupt: 'Acoustic barge-in', Cloud: 'Not required' },
      features: [
        { title: 'Voice input and output', text: 'The voice that reads replies can be changed independently of the transcription engine.' },
      ],
    },
    {
      id: 'silero-vad',
      name: 'Silero v4 VAD',
      category: 'Voice, AI & Safety',
      color: '#6366F1',
      preview: 'assets/skystrike-hud-settings.png',
      meta: 'Voice activity detection',
      summary: 'Detect when a spoken request starts and ends.',
      headline: 'Listen for speech on the device.',
      about: 'Silero helps distinguish speech from pauses and background sounds. Hold Right Ctrl and release it to finish a push-to-talk request.',
      specs: { Model: 'Silero v4 Neural VAD', Trigger: 'Right Ctrl or hands-free', Filtering: 'Echo & noise suppression', Runtime: 'Local ONNX' },
      features: [
        { title: 'Microphone selection', text: 'Check the live microphone level in Voice & Models.' },
      ],
    },
    {
      id: 'any-model',
      name: 'Model options',
      category: 'Voice, AI & Safety',
      color: '#F97316',
      preview: 'assets/skystrike-hud-switcher.png',
      meta: 'Model options',
      summary: 'Instant commands, local servers, and cloud providers.',
      headline: 'Decide where requests run.',
      about: 'Instant only handles built-in commands locally. Connect a server or an approved cloud provider for tasks that require a model.',
      specs: { Local: 'Ollama, LM Studio, vLLM', Cloud: 'Provider CLIs and API keys', Offline: 'Instant only', Access: 'Settings → AI & Providers' },
      features: [
        { title: 'Favorites', text: 'Star a model in the switcher to find it again quickly.' },
      ],
    },
    {
      id: 'esc-safety',
      name: 'Esc × 2 Stop',
      category: 'Voice, AI & Safety',
      color: '#EF4444',
      preview: 'assets/skystrike-hud-dark.png',
      meta: 'Stopping a task',
      summary: 'Press Escape twice, say “Stop”, or take back the mouse.',
      headline: 'Keep control while a task runs.',
      about: 'Press Escape twice or say “Stop” to cancel the current task. Physical mouse movement pauses Drive. A sensitive action needs a fresh physical F8 press.',
      specs: { Cancel: 'Esc twice', Takeover: 'Move the mouse', Confirm: 'F8', Decline: 'Esc' },
      features: [
        { title: 'Check before confirming', text: 'Make sure the target window and requested action are correct before pressing F8.' },
      ],
    },
    {
      id: 'guide-modes',
      name: 'Guide & Dry-Run',
      category: 'Voice, AI & Safety',
      color: '#22C55E',
      preview: 'assets/skystrike-hud-light.png',
      meta: 'Preview and control modes',
      summary: 'Point out controls or preview actions before enabling Drive.',
      headline: 'Start with a preview.',
      about: 'Dry-Run shows the planned steps without sending input. Guide can point out a control or explain how to use it. Select Drive to let the companion operate the desktop.',
      specs: { Guide: 'Visual callouts only', DryRun: 'Simulated plan preview', Drive: 'Explicit opt-in execution', Themes: 'Dark, Light & System' },
      features: [
        { title: 'Check the active mode', text: 'The mode appears at the top of the workspace alongside Settings.' },
      ],
    },
  ].map((m, index) => ({
    ...m,
    index,
    plateNum: String(index + 1).padStart(2, '0'),
    rgb: hexToRgb(m.color),
  }));

  const MODULE_BY_ID = new Map(MODULES.map((m) => [m.id, m]));

  const captures = [
    {
      id: 'skystrike-ui',
      title: '“Can you see the sidebar?”',
      alt: 'The navigation sidebar marked by an orange arrow and outline',
      still: 'assets/skystrike-sidebar.webp',
      description: 'SkyStrike points out the sidebar, highlights two more controls, then labels 22 targets in the demo window.',
    },
    {
      id: 'skystrike-win',
      title: '“Draw a golden cartoon dog in Paint.”',
      alt: 'A golden dog with brown ears and a red collar drawn in Windows Paint',
      still: 'assets/skystrike-paint.webp',
      description: 'A time-lapse of one request, from resizing the canvas and drawing each stroke to checking the finished dog.',
    },
    {
      id: 'skystrike-core',
      title: '“How do I find a word in Notepad?”',
      alt: 'The dark companion window explaining how to use Ctrl+F in Notepad',
      description: 'Hold Right Ctrl to talk or type your question. Choose a model and a voice below the input box.',
    },
    {
      id: 'skystrike-voice',
      title: 'Speech on your device',
      alt: 'Settings showing a local speech engine, the active microphone, and six cursor styles',
      description: 'Pick a microphone, try Parakeet V3 or Moonshine Base, and choose one of six cursor styles.',
    },
    {
      id: 'skystrike-providers',
      title: 'Switch models',
      alt: 'The provider list and starred models in the SkyStrike model switcher',
      description: 'Choose Instant only for shortcuts, connect a local server, or approve a cloud destination.',
    },
    {
      id: 'skyproto',
      title: 'A smaller workspace',
      alt: 'The compact SkyStrike window answering a question about Notepad',
      description: 'The compact view keeps the microphone, target window, and last reply together.',
    },
  ];

  const stills = new Map(captures.filter((item) => item.still).map((item) => [item.id, item.still]));
  const logo = 'assets/skystrike-logo.png';

  const TINT_COLORS = {
    obsidian: [7, 8, 12],
    slate: [11, 15, 23],
    prussian: [10, 22, 29],
    bronze: [22, 17, 13],
    indigo: [11, 16, 32],
  };

  const plateImageCache = new Map();
  const realLogoImg = new Image();
  realLogoImg.decoding = 'async';
  realLogoImg.src = logo;

  function getCachedImage(src) {
    if (!src) return realLogoImg;
    if (plateImageCache.has(src)) return plateImageCache.get(src);
    const img = new Image();
    img.decoding = 'async';
    img.src = src;
    plateImageCache.set(src, img);
    return img;
  }

  for (const mod of MODULES) {
    mod.canvasPlate = stills.get(mod.id) || mod.preview;
    mod.iconUrl = mod.useRealLogo ? logo : mod.canvasPlate;
    mod.haloRgb = mod.rgb;
    getCachedImage(mod.canvasPlate);
  }

  function traceRoundedRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  function drawSkyStrikePlate(ctx, img, cx, cy, w, h, isHovered, hoverT) {
    const x = cx - w * 0.5;
    const y = cy - h * 0.5;
    const r = clamp(w * 0.085, 5, 12);

    ctx.save();
    ctx.shadowColor = 'rgba(0, 0, 0, 0.58)';
    ctx.shadowBlur = isHovered ? 24 : 14;
    ctx.shadowOffsetY = isHovered ? 10 : 6;

    // Dark obsidian backing frame
    traceRoundedRect(ctx, x, y, w, h, r);
    ctx.fillStyle = '#0b0e15';
    ctx.fill();
    ctx.restore();

    // Clipped real SkyStrike screenshot (cover crop anchored near top HUD bar)
    if (img && img.complete && img.naturalWidth > 0) {
      ctx.save();
      traceRoundedRect(ctx, x + 1, y + 1, w - 2, h - 2, Math.max(3, r - 1));
      ctx.clip();

      const imgRatio = img.naturalWidth / img.naturalHeight;
      const boxRatio = w / h;
      let sw = img.naturalWidth;
      let sh = img.naturalHeight;
      let sx = 0;
      let sy = 0;
      if (imgRatio > boxRatio) {
        sw = img.naturalHeight * boxRatio;
        sx = (img.naturalWidth - sw) * 0.5;
      } else {
        sh = img.naturalWidth / boxRatio;
        sy = 0;
      }
      ctx.drawImage(img, sx, sy, sw, sh, x + 1, y + 1, w - 2, h - 2);

      // Subtle glass top highlight sheen
      const sheen = ctx.createLinearGradient(x, y, x, y + h * 0.4);
      sheen.addColorStop(0, 'rgba(255, 255, 255, 0.12)');
      sheen.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = sheen;
      ctx.fillRect(x + 1, y + 1, w - 2, h * 0.4);
      ctx.restore();
    }

    // Crisp smoked-glass bezel border (glows Strike Orange when hovered)
    ctx.save();
    traceRoundedRect(ctx, x + 0.5, y + 0.5, w - 1, h - 1, r);
    ctx.strokeStyle = hoverT > 0.04
      ? `rgba(255, 132, 61, ${(0.35 + 0.6 * hoverT).toFixed(3)})`
      : 'rgba(244, 241, 234, 0.22)';
    ctx.lineWidth = hoverT > 0.04 ? 1.5 : 1;
    ctx.stroke();

    if (hoverT > 0.04) {
      traceRoundedRect(ctx, x - 5, y - 5, w + 10, h + 10, r + 5);
      ctx.strokeStyle = `rgba(244, 241, 234, ${(0.75 * hoverT).toFixed(3)})`;
      ctx.lineWidth = 1.15;
      ctx.stroke();
    }
    ctx.restore();
  }

  const IDLE_SPHERE_SPEED = 0.00084;

  class SkyStrikeSpatialEngine {
    constructor(canvas, onSelectId) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.onSelectId = onSelectId;

      this.width = window.innerWidth;
      this.height = window.innerHeight;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      this.bgRgb = [...TINT_COLORS.obsidian];
      this.targetBgRgb = [...TINT_COLORS.obsidian];

      this.scrollProgress = 0;
      this.heroCalm = 1;
      this.sphereWeight = 0;
      this.galleryWeight = 0;

      this.pointerX = 0;
      this.pointerY = 0;
      this.clientX = -999;
      this.clientY = -999;
      this.smoothPointerX = 0;
      this.smoothPointerY = 0;
      this.pointerOverInteractiveDom = false;

      this.rotY = 0.42;
      this.rotX = -0.16;
      this.velY = 0;
      this.velX = 0;
      this.sphereSpinSpeed = IDLE_SPHERE_SPEED;
      this.sphereTiltX = 0;
      this.sphereTiltY = 0;
      this.orbitPhase = 0;
      this.sphereCenterX = this.width * 0.65;
      this.sphereCenterY = this.height * 0.5;
      this.sphereRadius = Math.min(this.width * 0.275, this.height * 0.37);

      this.isDragging = false;
      this.dragMoved = false;
      this.dragCoast = false;
      this.lastDragX = 0;
      this.lastDragY = 0;
      this.lastFrameTime = 0;

      this.hitTargets = [];
      this.hoveredHit = null;
      this.pinnedSphereNode = null;
      this._lastTipId = '';

      this.tipEl = document.getElementById('nv-canvas-tip');
      this.tipDotEl = document.getElementById('nv-canvas-tip-dot');
      this.tipTitleEl = document.getElementById('nv-canvas-tip-title');
      this.tipSubEl = document.getElementById('nv-canvas-tip-sub');

      this._buildGalleryNodes();
      this._buildSphereNodes();
      this._resize();
      this._bindEvents();
    }

    _buildGalleryNodes() {
      // Keep the peripheral thumbnails out of the central capture.
      const curated = [
        { id: 'skystrike-ui', isLogo: true, xNorm: -0.84, yNorm: -0.44, zBase: 0.55, size: 84 },
        { id: 'skystrike-core', isLogo: false, xNorm: 0.86, yNorm: -0.38, zBase: 0.96, size: 158 },
        { id: 'skystrike-providers', isLogo: false, xNorm: -0.86, yNorm: 0.36, zBase: 1.42, size: 164 },
        { id: 'cursor-orbital', isLogo: true, xNorm: 0.84, yNorm: 0.34, zBase: 1.88, size: 86 },
        { id: 'skystrike-voice', isLogo: false, xNorm: -0.80, yNorm: -0.14, zBase: 2.34, size: 162 },
        { id: 'skyproto', isLogo: false, xNorm: 0.82, yNorm: -0.22, zBase: 2.82, size: 156 },
        { id: 'parakeet-v3', isLogo: false, xNorm: -0.84, yNorm: 0.44, zBase: 3.30, size: 156 },
        { id: 'skystrike-ui', isLogo: true, xNorm: 0.85, yNorm: 0.40, zBase: 3.78, size: 84 },
        { id: 'guide-modes', isLogo: false, xNorm: -0.82, yNorm: -0.40, zBase: 4.26, size: 152 },
        { id: 'skystrike-win', isLogo: false, xNorm: 0.84, yNorm: 0.08, zBase: 4.74, size: 166 },
        { id: 'cursor-orbital', isLogo: true, xNorm: -0.84, yNorm: 0.14, zBase: 5.22, size: 82 },
        { id: 'any-model', isLogo: false, xNorm: 0.80, yNorm: -0.42, zBase: 5.70, size: 158 },
      ];

      this.galleryNodes = curated.map((c, i) => ({
        mod: MODULE_BY_ID.get(c.id) || MODULES[0],
        isLogo: c.isLogo,
        xNorm: c.xNorm,
        yNorm: c.yNorm,
        zBase: c.zBase,
        size: c.size,
        driftSeed: i * 1.43,
      }));

      this.ambientMotes = [];
      for (let i = 0; i < 18; i++) {
        const side = i % 2 === 0 ? -1 : 1;
        this.ambientMotes.push({
          xNorm: side * (0.64 + ((i * 19) % 30) / 100),
          yNorm: -0.68 + ((i * 37) % 136) / 100,
          zBase: 0.45 + i * 0.42,
          r: 1.4 + (i % 3) * 0.7,
          warm: i % 3 === 0,
        });
      }
    }

    _buildSphereNodes() {
      this.sphereNodes = [];
      const goldenAngle = Math.PI * (3 - Math.sqrt(5));
      const count = MODULES.length;

      // 18 SkyStrike modules orbiting as real framed SkyStrike live captures + iconic SkyStrike Orbital Badges
      for (let i = 0; i < count; i++) {
        const mod = MODULES[i];
        const isLogo = Boolean(mod.useRealLogo);
        const y = 1 - (i / Math.max(1, count - 1)) * 1.72 - 0.14;
        const r = Math.sqrt(Math.max(0.02, 1 - y * y));
        const theta = goldenAngle * i;
        this.sphereNodes.push({
          mod,
          isLogo,
          x: Math.cos(theta) * r,
          y,
          z: Math.sin(theta) * r,
          size: isLogo ? 52 : 76,
          hoverScale: 1,
          isPrimary: true,
          isStar: false,
          pinBlend: 0,
          pinX: 0,
          pinY: 0,
          pinSize: 0,
        });
      }

        const starCount = 46;
      for (let i = 0; i < starCount; i++) {
        const mod = MODULES[i % count];
        const y = 1 - ((i + 0.5) / starCount) * 1.92;
        const r = Math.sqrt(Math.max(0.01, 1 - y * y));
        const theta = goldenAngle * (i + count) + 0.45;
        const shellR = i % 3 === 0 ? 1.12 : 0.84;
        this.sphereNodes.push({
          mod,
          isLogo: false,
          x: Math.cos(theta) * r * shellR,
          y: y * shellR,
          z: Math.sin(theta) * r * shellR,
          size: i % 4 === 0 ? 22 : 16,
          warmStar: i % 4 === 0,
          hoverScale: 1,
          isPrimary: false,
          isStar: true,
          pinBlend: 0,
          pinX: 0,
          pinY: 0,
          pinSize: 0,
        });
      }
    }

    _resize() {
      this.width = window.innerWidth;
      this.height = window.innerHeight;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(this.width * this.dpr);
      this.canvas.height = Math.round(this.height * this.dpr);
      this.canvas.style.width = `${this.width}px`;
      this.canvas.style.height = `${this.height}px`;
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      this.pinnedSphereNode = null;
    }

    _isInteractiveDom(target) {
      if (!target || !(target instanceof Element)) return false;
      return Boolean(
        target.closest(
          'a, button, dialog, video, details, summary, input, header, .nv-overlay-backdrop, .nv-about-card, .nv-chapters-drawer, .nv-scrubber, .nv-archive-section'
        )
      );
    }

    _bindEvents() {
      window.addEventListener('resize', () => this._resize(), { passive: true });

      window.addEventListener('pointermove', (e) => {
        this.clientX = e.clientX;
        this.clientY = e.clientY;
        this.pointerX = (e.clientX / (this.width || 1) - 0.5) * 2;
        this.pointerY = (e.clientY / (this.height || 1) - 0.5) * 2;
        this.pointerOverInteractiveDom = this._isInteractiveDom(e.target);

        if (this.isDragging) {
          const dx = e.clientX - this.lastDragX;
          const dy = e.clientY - this.lastDragY;
          if (Math.abs(dx) + Math.abs(dy) > 3) {
            this.dragMoved = true;
            this.pinnedSphereNode = null;
          }
          this.rotY += dx * 0.0062;
          this.rotX = clamp(this.rotX + dy * 0.0046, -1.12, 1.12);
          this.velY = dx * 0.0022;
          this.velX = dy * 0.0016;
          this.lastDragX = e.clientX;
          this.lastDragY = e.clientY;
        }

        this._updateHover(e.target);
      }, { passive: true });

      const clearPointer = () => {
        this.isDragging = false;
        this.dragMoved = false;
        document.body.classList.remove('is-sphere-grabbing');
        this.clientX = -999;
        this.clientY = -999;
        this.pointerOverInteractiveDom = false;
        this.hoveredHit = null;
        this.pinnedSphereNode = null;
        document.body.classList.remove('is-canvas-hover', 'is-sphere-grab');
        this._hideTip();
      };

      document.addEventListener('mouseleave', clearPointer);
      window.addEventListener('blur', clearPointer);
      window.addEventListener('pointercancel', clearPointer);

      window.addEventListener('pointerdown', (e) => {
        if (this.sphereWeight > 0.42 && !this._isInteractiveDom(e.target) && e.button === 0) {
          this.isDragging = true;
          this.dragMoved = false;
          this.dragCoast = false;
          this.lastDragX = e.clientX;
          this.lastDragY = e.clientY;
          document.body.classList.add('is-sphere-grabbing');
        }
      });

      window.addEventListener('pointerup', () => {
        if (this.isDragging) {
          this.isDragging = false;
          this.dragCoast = this.dragMoved && (Math.abs(this.velY) + Math.abs(this.velX) > 0.00045);
          document.body.classList.remove('is-sphere-grabbing');
        }
      });

      window.addEventListener('click', (e) => {
        if (this.dragMoved) {
          this.dragMoved = false;
          return;
        }
        if (this._isInteractiveDom(e.target)) return;
        const hit = this._hitTest(e.clientX, e.clientY);
        if (hit) {
          this.onSelectId(hit.mod.id);
        }
      });
    }

    _hitTest(x, y) {
      // Check currently pinned foreground plate/badge FIRST so orbiting background plates never steal focus
      if (this.sphereWeight > 0.35 && this.pinnedSphereNode && !this.dragMoved) {
        const pinned = this.pinnedSphereNode;
        const baseSize = pinned.pinSize || pinned.size;
        const drawW = baseSize * (pinned.hoverScale || 1);
        const drawH = pinned.isLogo ? drawW : drawW * 0.625;
        const halfW = Math.max(drawW * 0.5 + 10, 30);
        const halfH = Math.max(drawH * 0.5 + 10, 24);
        if (x >= pinned.pinX - halfW && x <= pinned.pinX + halfW && y >= pinned.pinY - halfH && y <= pinned.pinY + halfH) {
          return {
            mod: pinned.mod,
            node: pinned,
            cx: pinned.pinX,
            cy: pinned.pinY,
            size: baseSize,
            isSphere: true,
            isPinned: true,
          };
        }
      }

      for (let i = this.hitTargets.length - 1; i >= 0; i--) {
        const t = this.hitTargets[i];
        if (x >= t.x && x <= t.x + t.w && y >= t.y && y <= t.y + t.h) {
          return t;
        }
      }
      return null;
    }

    _applyHoverHit(hit) {
      if (hit && hit.isSphere && hit.node && this.sphereWeight > 0.35 && !this.isDragging) {
        if (this.pinnedSphereNode !== hit.node) {
          hit.node.pinX = hit.cx;
          hit.node.pinY = hit.cy;
          hit.node.pinSize = hit.size;
          hit.node.pinBlend = 1;
          this.pinnedSphereNode = hit.node;
        }
      } else {
        this.pinnedSphereNode = null;
      }

      this.hoveredHit = hit;

      if (hit) {
        document.body.classList.add('is-canvas-hover');
        document.body.classList.remove('is-sphere-grab');
        if (this.tipEl && this.tipTitleEl && this.tipSubEl) {
          if (this._lastTipId !== hit.mod.id) {
            this._lastTipId = hit.mod.id;
            this.tipTitleEl.textContent = hit.mod.name;
            this.tipSubEl.textContent = `${hit.mod.category} · Click to inspect`;
            if (this.tipDotEl) {
              this.tipDotEl.style.background = hit.mod.color;
              this.tipDotEl.style.color = hit.mod.color;
            }
          }
          const tx = clamp(this.clientX + 16, 12, this.width - 256);
          const ty = clamp(this.clientY - 48, 12, this.height - 68);
          this.tipEl.style.transform = `translate3d(${tx}px, ${ty}px, 0)`;
          this.tipEl.classList.add('is-visible');
          this.tipEl.setAttribute('aria-hidden', 'false');
        }
      } else {
        document.body.classList.remove('is-canvas-hover');
        if (this.sphereWeight > 0.45 && !this.isDragging) {
          document.body.classList.add('is-sphere-grab');
        } else {
          document.body.classList.remove('is-sphere-grab');
        }
        this._hideTip();
      }
    }

    _updateHover(domTarget) {
      if (this._isInteractiveDom(domTarget)) {
        this.hoveredHit = null;
        this.pinnedSphereNode = null;
        document.body.classList.remove('is-canvas-hover', 'is-sphere-grab');
        this._hideTip();
        return;
      }
      this._applyHoverHit(this._hitTest(this.clientX, this.clientY));
    }

    _hideTip() {
      if (!this.tipEl) return;
      this._lastTipId = '';
      this.tipEl.classList.remove('is-visible');
      this.tipEl.setAttribute('aria-hidden', 'true');
    }

    setTargetTint(rgb) {
      this.targetBgRgb = rgb;
    }

    render(now) {
      const t = now * 0.001;
      const dt = this.lastFrameTime ? clamp((now - this.lastFrameTime) * 0.001, 0.001, 0.05) : 1 / 60;
      this.lastFrameTime = now;
      const ctx = this.ctx;
      const w = this.width;
      const h = this.height;

      const tintLerp = REDUCED_MOTION ? 1 : 0.075;
      this.bgRgb[0] = lerp(this.bgRgb[0], this.targetBgRgb[0], tintLerp);
      this.bgRgb[1] = lerp(this.bgRgb[1], this.targetBgRgb[1], tintLerp);
      this.bgRgb[2] = lerp(this.bgRgb[2], this.targetBgRgb[2], tintLerp);

      const bgCss = `rgb(${Math.round(this.bgRgb[0])}, ${Math.round(this.bgRgb[1])}, ${Math.round(this.bgRgb[2])})`;
      if (this.lastTint !== bgCss) {
        document.documentElement.style.setProperty('--nv-bg', bgCss);
        this.lastTint = bgCss;
      }
      ctx.clearRect(0, 0, w, h);

      const vig = ctx.createRadialGradient(w * 0.5, h * 0.45, Math.min(w, h) * 0.16, w * 0.5, h * 0.5, Math.max(w, h) * 0.78);
      vig.addColorStop(0, 'rgba(0, 0, 0, 0)');
      vig.addColorStop(1, 'rgba(2, 3, 6, 0.42)');
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, w, h);

      const pLerp = REDUCED_MOTION ? 0 : 0.06;
      this.smoothPointerX = lerp(this.smoothPointerX, this.pointerX, pLerp);
      this.smoothPointerY = lerp(this.smoothPointerY, this.pointerY, pLerp);

      this.hitTargets = [];

      if (this.galleryWeight > 0.01) {
        this._renderSpatialGallery(ctx, w, h, t);
      }

      if (this.sphereWeight > 0.01) {
        this._renderOrbitSphere(ctx, w, h, dt);
      }

      if (this.clientX >= 0 && !this.isDragging && !this.pointerOverInteractiveDom && (this.sphereWeight > 0.35 || this.galleryWeight > 0.2)) {
        this._applyHoverHit(this._hitTest(this.clientX, this.clientY));
      } else if (!this.hitTargets.length || this.pointerOverInteractiveDom) {
        this._applyHoverHit(null);
      }
    }

    _renderSpatialGallery(ctx, w, h, t) {
      const isMobile = w < 640;
      const cameraZ = this.scrollProgress * 6.5;
      const focal = 1.46;
      const cx = w * 0.5;
      const cy = h * 0.5;
      const parallaxX = this.smoothPointerX * (isMobile ? 0 : 28);
      const parallaxY = this.smoothPointerY * (isMobile ? 0 : 18);

      const centerKeepout = Math.max(520, w * 0.34);
      const heroFade = lerp(1, isMobile ? 0.25 : 0.64, this.heroCalm);

        ctx.save();
      for (const m of this.ambientMotes) {
        let relZ = (m.zBase - cameraZ) % 7.2;
        if (relZ < 0.18) relZ += 7.2;
        if (relZ > 6.0) continue;

        const persp = focal / (relZ + 0.55);
        const sx = cx + m.xNorm * w * (isMobile ? 0.84 : 0.62) * persp - parallaxX * (0.4 / relZ);
        const sy = cy + m.yNorm * h * 0.54 * persp - parallaxY * (0.4 / relZ);
        const radius = m.r * persp * (isMobile ? 0.7 : 1);

        const frameAperture = smoothstep(centerKeepout * 0.86, centerKeepout * 1.24, Math.abs(sx - cx));
        const depthAlpha = smoothstep(5.8, 2.0, relZ) * smoothstep(0.18, 0.72, relZ) * frameAperture;
        const alpha = depthAlpha * 0.3 * heroFade * this.galleryWeight;
        if (alpha < 0.015) continue;

        ctx.fillStyle = m.warm
          ? `rgba(255, 106, 26, ${(alpha * 0.85).toFixed(3)})`
          : `rgba(244, 241, 234, ${(alpha * 0.65).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(sx, sy, Math.max(0.8, radius), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

        const projected = [];
      for (const node of this.galleryNodes) {
        let relZ = (node.zBase - cameraZ) % 6.6;
        if (relZ < 0.18) relZ += 6.6;
        if (relZ > 5.4) continue;

        const persp = focal / (relZ + 0.52);
        const floatY = REDUCED_MOTION ? 0 : Math.sin(t * 0.65 + node.driftSeed) * 6;
        const spreadX = isMobile ? 0.84 : lerp(0.64, 0.76, this.heroCalm);
        const sx = cx + node.xNorm * w * spreadX * persp - parallaxX * clamp(1 / relZ, 0.25, 1.5);
        const sy = cy + node.yNorm * h * 0.56 * persp + floatY - parallaxY * clamp(1 / relZ, 0.25, 1.5);
        const drawSize = node.size * persp * (isMobile ? 0.56 : 1);

        if (Math.abs(sx - cx) < 450 + drawSize * 0.55 || sy < 95) continue;
        const edge = Math.min(sx, w - sx) - drawSize * 0.55;
        if (edge < 0) continue;

        const edgeAperture = smoothstep(centerKeepout * 0.76, centerKeepout * 1.18, Math.abs(sx - cx));
        if (edgeAperture < 0.04) continue;

        const nearFade = smoothstep(0.18, 0.74, relZ);
        const farFade = smoothstep(5.2, 1.35, relZ);
        const focusFactor = nearFade * farFade * edgeAperture * smoothstep(0, 55, edge);

        projected.push({
          node,
          relZ,
          sx,
          sy,
          drawSize,
          alpha: focusFactor * heroFade * this.galleryWeight,
        });
      }

      projected.sort((a, b) => b.relZ - a.relZ);

      for (const p of projected) {
        if (p.alpha < 0.08) continue;
        const mod = p.node.mod;
        const [cr, cg, cb] = mod.haloRgb || [255, 106, 26];
        const isHovered = this.hoveredHit && this.hoveredHit.mod.id === mod.id && this.sphereWeight < 0.4;
        const drawW = isHovered ? p.drawSize * 1.09 : p.drawSize;
        const drawH = p.node.isLogo ? drawW : drawW * 0.625;
        const x = p.sx - drawW * 0.5;
        const y = p.sy - drawH * 0.5;

        ctx.save();
        const haloRadius = Math.max(drawW, drawH) * (isHovered ? 1.25 : 0.92);
        const haloAlpha = clamp((isHovered ? 0.42 : 0.2) * p.alpha, 0, 0.48);
        const grad = ctx.createRadialGradient(p.sx, p.sy, drawH * 0.16, p.sx, p.sy, haloRadius);
        grad.addColorStop(0, `rgba(${cr}, ${cg}, ${cb}, ${haloAlpha.toFixed(3)})`);
        grad.addColorStop(0.55, `rgba(${cr}, ${cg}, ${cb}, ${(haloAlpha * 0.3).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${cr}, ${cg}, ${cb}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, haloRadius, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = clamp(isHovered ? 1 : p.alpha * (p.node.isLogo ? 0.96 : 0.88), 0, 1);
        if (p.node.isLogo) {
          if (realLogoImg && realLogoImg.complete && realLogoImg.naturalWidth > 0) {
            ctx.drawImage(realLogoImg, x, y, drawW, drawH);
          }
        } else {
          const img = getCachedImage(mod.canvasPlate);
          drawSkyStrikePlate(ctx, img, p.sx, p.sy, drawW, drawH, isHovered, isHovered ? 1 : 0);
        }
        ctx.restore();

        if (p.alpha > 0.16 && p.relZ < 3.9) {
          const hitPad = Math.max(6, drawH * 0.08);
          this.hitTargets.push({
            mod,
            x: x - hitPad,
            y: y - hitPad,
            w: drawW + hitPad * 2,
            h: drawH + hitPad * 2,
          });
        }
      }
    }

    _projectSpherePoint(x, y, z, cosY, sinY, cosX, sinX, radius, centerX, centerY, cameraDist) {
      const x1 = x * cosY - z * sinY;
      const z1 = x * sinY + z * cosY;
      const y2 = y * cosX - z1 * sinX;
      const z2 = y * sinX + z1 * cosX;
      const persp = cameraDist / (cameraDist - z2);
      return {
        sx: centerX + x1 * radius * persp,
        sy: centerY + y2 * radius * persp,
        z: z2,
        persp,
      };
    }

    _drawOrbitalRings(ctx, cosY, sinY, cosX, sinX, radius, centerX, centerY, cameraDist, weight) {
      ctx.save();
      const latitudes = [
        { lat: -0.68, color: 'rgba(244, 241, 234, 0.11)' },
        { lat: 0, color: 'rgba(255, 106, 26, 0.3)' },
        { lat: 0.68, color: 'rgba(244, 241, 234, 0.11)' },
      ];

      for (const ring of latitudes) {
        const y = Math.sin(ring.lat);
        const rr = Math.cos(ring.lat);
        ctx.beginPath();
        for (let s = 0; s <= 72; s++) {
          const a = (s / 72) * Math.PI * 2;
          const pt = this._projectSpherePoint(Math.cos(a) * rr, y, Math.sin(a) * rr, cosY, sinY, cosX, sinX, radius, centerX, centerY, cameraDist);
          if (s === 0) ctx.moveTo(pt.sx, pt.sy);
          else ctx.lineTo(pt.sx, pt.sy);
        }
        ctx.globalAlpha = weight;
        ctx.strokeStyle = ring.color;
        ctx.lineWidth = ring.lat === 0 ? 1.1 : 0.75;
        ctx.stroke();
      }

      for (let m = 0; m < 4; m++) {
        const lon = (m / 4) * Math.PI;
        const cosL = Math.cos(lon);
        const sinL = Math.sin(lon);
        ctx.beginPath();
        for (let s = 0; s <= 72; s++) {
          const a = (s / 72) * Math.PI * 2;
          const pt = this._projectSpherePoint(Math.cos(a) * cosL, Math.sin(a), Math.cos(a) * sinL, cosY, sinY, cosX, sinX, radius, centerX, centerY, cameraDist);
          if (s === 0) ctx.moveTo(pt.sx, pt.sy);
          else ctx.lineTo(pt.sx, pt.sy);
        }
        ctx.globalAlpha = weight * 0.85;
        ctx.strokeStyle = 'rgba(244, 241, 234, 0.08)';
        ctx.lineWidth = 0.75;
        ctx.stroke();
      }
      ctx.restore();
    }

    _renderOrbitSphere(ctx, w, h, dt) {
      const isMobile = w <= 760;
      const dtScale = clamp(dt * 60, 0.06, 3.0);

      const radius = isMobile ? Math.min(w * 0.36, h * 0.20) : Math.min(w * 0.23, h * 0.32);
      const centerX = isMobile ? w * 0.5 : w * 0.682;
      const centerY = isMobile ? h * 0.71 : h * 0.54;
      this.sphereRadius = radius;
      this.sphereCenterX = centerX;
      this.sphereCenterY = centerY;

      if (this.sphereWeight <= 0.35) {
        this.pinnedSphereNode = null;
      }

      if (!this.isDragging && !REDUCED_MOTION) {
        if (this.dragCoast) {
          const coastDamp = Math.pow(0.93, dtScale);
          this.velY *= coastDamp;
          this.velX *= coastDamp;
          if (Math.abs(this.velY) + Math.abs(this.velX) < 0.00025) this.dragCoast = false;
        } else {
          const damp = Math.pow(0.94, dtScale);
          this.velY *= damp;
          this.velX *= damp;
          if (Math.abs(this.velY) < 0.000006) this.velY = 0;
          if (Math.abs(this.velX) < 0.000006) this.velX = 0;
        }

        this.sphereSpinSpeed = lerp(this.sphereSpinSpeed, IDLE_SPHERE_SPEED, 1 - Math.pow(1 - 0.08, dtScale));
        this.rotY += (this.sphereSpinSpeed + this.velY) * dtScale;
        this.rotX = clamp(this.rotX + this.velX * dtScale, -1.08, 1.08);

        const tiltRate = 1 - Math.pow(1 - 0.06, dtScale);
        this.sphereTiltX = lerp(this.sphereTiltX, this.pointerX * 0.1, tiltRate);
        this.sphereTiltY = lerp(this.sphereTiltY, this.pointerY * 0.07, tiltRate);
        this.orbitPhase += dt * (this.sphereSpinSpeed / IDLE_SPHERE_SPEED);
      }

      const effRotY = this.rotY + this.sphereTiltX;
      const effRotX = this.rotX + this.sphereTiltY;
      this.canvas.dataset.sphereRotY = effRotY.toFixed(6);
      this.canvas.dataset.pinnedId = this.pinnedSphereNode ? this.pinnedSphereNode.mod.id : '';
      this.canvas.dataset.pinnedCoords = this.pinnedSphereNode
        ? `${this.pinnedSphereNode.pinX.toFixed(1)},${this.pinnedSphereNode.pinY.toFixed(1)}`
        : '';

      const cosY = Math.cos(effRotY);
      const sinY = Math.sin(effRotY);
      const cosX = Math.cos(effRotX);
      const sinX = Math.sin(effRotX);
      const cameraDist = 2.78;
      const settle = lerp(1.18, 1, smoothstep(0, 1, this.sphereWeight));

      const coreGrad = ctx.createRadialGradient(centerX, centerY, radius * 0.05, centerX, centerY, radius * 1.35);
      coreGrad.addColorStop(0, `rgba(255, 106, 26, ${(0.1 * this.sphereWeight).toFixed(3)})`);
      coreGrad.addColorStop(0.45, `rgba(56, 189, 248, ${(0.045 * this.sphereWeight).toFixed(3)})`);
      coreGrad.addColorStop(1, 'rgba(7, 8, 12, 0)');
      ctx.fillStyle = coreGrad;
      ctx.fillRect(0, 0, w, h);

      this._drawOrbitalRings(ctx, cosY, sinY, cosX, sinX, radius * settle, centerX, centerY, cameraDist, this.sphereWeight);

      const projected = [];
      const scaleLerp = 1 - Math.pow(1 - 0.28, dtScale);
      const releaseDecay = Math.exp(-8.5 * dt);

      for (const node of this.sphereNodes) {
        const pt = this._projectSpherePoint(node.x, node.y, node.z, cosY, sinY, cosX, sinX, radius * settle, centerX, centerY, cameraDist);
        const scale = pt.persp * (0.68 + (pt.z + 1) * 0.24);
        const size = node.size * scale * (isMobile ? 0.68 : 1);
        const isHovered = Boolean(this.pinnedSphereNode === node && !this.isDragging && this.sphereWeight >= 0.35);

        if (isHovered) {
          node.pinBlend = 1;
        } else if (node.pinBlend > 0) {
          node.pinBlend = REDUCED_MOTION ? 0 : node.pinBlend * releaseDecay;
          if (node.pinBlend < 0.004) node.pinBlend = 0;
        }

        const blend = node.pinBlend;
        const drawX = blend > 0 ? lerp(pt.sx, node.pinX, blend) : pt.sx;
        const drawY = blend > 0 ? lerp(pt.sy, node.pinY, blend) : pt.sy;
        const drawBaseSize = blend > 0 ? lerp(size, node.pinSize || size, blend) : size;
        const drawZ = blend > 0 ? lerp(pt.z, 1.0, blend) : pt.z;

        const targetHoverScale = isHovered ? 1.26 : 1;
        node.hoverScale = REDUCED_MOTION ? targetHoverScale : lerp(node.hoverScale, targetHoverScale, scaleLerp);
        if (Math.abs(node.hoverScale - targetHoverScale) < 0.001) node.hoverScale = targetHoverScale;

        projected.push({
          node,
          x: drawX,
          y: drawY,
          z: drawZ,
          size: drawBaseSize,
          isHovered,
          pinBlend: blend,
        });
      }

      projected.sort((a, b) => {
        if (a.isHovered !== b.isHovered) return a.isHovered ? 1 : -1;
        if ((a.pinBlend > 0.02) !== (b.pinBlend > 0.02)) return a.pinBlend > 0.02 ? 1 : -1;
        return a.z - b.z;
      });

      for (const p of projected) {
        const depthNorm = clamp((p.z + 1) * 0.5, 0, 1);
        const mod = p.node.mod;
        const [cr, cg, cb] = mod.haloRgb || [255, 106, 26];

        if (p.node.isStar) {
          ctx.save();
          ctx.globalAlpha = (0.18 + depthNorm * 0.38) * this.sphereWeight;
          ctx.fillStyle = p.node.warmStar ? 'rgba(255, 106, 26, 0.78)' : 'rgba(244, 241, 234, 0.72)';
          ctx.beginPath();
          ctx.arc(p.x, p.y, Math.max(1.1, p.size * 0.095), 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
          continue;
        }

        const baseAlpha = (0.32 + depthNorm * 0.68) * this.sphereWeight;
        if (baseAlpha < 0.04 && p.pinBlend <= 0.01) continue;

        const hoverT = clamp((p.node.hoverScale - 1) / 0.26, 0, 1);
        const drawW = p.size * p.node.hoverScale;
        const drawH = p.node.isLogo ? drawW : drawW * 0.625;
        const halfW = drawW * 0.5;
        const halfH = drawH * 0.5;

        ctx.save();
        const pulse = (REDUCED_MOTION || p.isHovered) ? 1 : (0.94 + Math.sin(this.orbitPhase * 1.6 + mod.index * 0.7) * 0.06);
        const haloR = Math.max(drawW, drawH) * lerp(0.88, 1.32, hoverT) * pulse;
        const haloA = clamp(lerp(0.26, 0.54, hoverT) * lerp(baseAlpha, 1, hoverT * 0.75), 0, 0.62);
        const grad = ctx.createRadialGradient(p.x, p.y, drawH * 0.12, p.x, p.y, haloR);
        grad.addColorStop(0, `rgba(${cr}, ${cg}, ${cb}, ${haloA.toFixed(3)})`);
        grad.addColorStop(0.55, `rgba(${cr}, ${cg}, ${cb}, ${(haloA * 0.34).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${cr}, ${cg}, ${cb}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(p.x, p.y, haloR, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = clamp(lerp(baseAlpha, 1, hoverT), 0, 1);

        if (p.node.isLogo) {
          if (hoverT > 0.04) {
            ctx.strokeStyle = `rgba(244, 241, 234, ${(0.88 * hoverT).toFixed(3)})`;
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.arc(p.x, p.y, halfW + 7, 0, Math.PI * 2);
            ctx.stroke();
          }
          if (realLogoImg && realLogoImg.complete && realLogoImg.naturalWidth > 0) {
            ctx.drawImage(realLogoImg, p.x - halfW, p.y - halfH, drawW, drawH);
          }
        } else {
          const img = getCachedImage(mod.canvasPlate);
          drawSkyStrikePlate(ctx, img, p.x, p.y, drawW, drawH, p.isHovered, hoverT);
        }
        ctx.restore();

        if (p.node.isPrimary && p.z > -0.22 && this.sphereWeight > 0.35) {
          const hitPad = Math.max(6, (30 - drawH) * 0.35);
          this.hitTargets.push({
            mod,
            node: p.node,
            cx: p.x,
            cy: p.y,
            size: p.size,
            isSphere: true,
            x: p.x - halfW - hitPad,
            y: p.y - halfH - hitPad,
            w: drawW + hitPad * 2,
            h: drawH + hitPad * 2,
          });
        }
      }
    }
  }

  function renderCatalogueIndex(onSelectId) {
    const listEl = document.getElementById('nv-catalogue-list');
    const filterBar = document.getElementById('nv-filter-bar');
    if (!listEl) return;

    if (filterBar) {
      const counts = new Map();
      for (const mod of MODULES) {
        counts.set(mod.category, (counts.get(mod.category) || 0) + 1);
      }
      const categories = ['All', ...counts.keys()];
      filterBar.innerHTML = '';
      categories.forEach((cat, idx) => {
        const pill = document.createElement('button');
        pill.type = 'button';
        pill.className = `nv-filter-pill${idx === 0 ? ' is-active' : ''}`;
        pill.setAttribute('aria-pressed', String(idx === 0));
        pill.dataset.cat = cat;
        const count = cat === 'All' ? MODULES.length : counts.get(cat);
        pill.textContent = `${cat} (${count})`;
        filterBar.appendChild(pill);
      });
    }

    const drawList = (category) => {
      const filtered = category === 'All' ? MODULES : MODULES.filter((m) => m.category === category);
      listEl.innerHTML = '';
      const frag = document.createDocumentFragment();

      filtered.forEach((mod) => {
        const li = document.createElement('li');
        li.className = 'nv-cat-row';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'nv-cat-btn';
        btn.style.setProperty('--row-color', mod.color);
        btn.innerHTML = `
          <span class="nv-cat-num">${mod.plateNum}</span>
          <span class="nv-cat-thumb${mod.useRealLogo ? ' is-logo' : ''}"><img src="${mod.iconUrl}" alt="" width="62" height="40" loading="lazy"></span>
          <span class="nv-cat-name">${mod.name}</span>
          <span class="nv-cat-summary">${mod.summary}</span>
          <span class="nv-cat-discipline">${mod.category}</span>
          <span class="nv-cat-inspect">Inspect</span>
        `;
        btn.addEventListener('click', () => onSelectId(mod.id));
        li.appendChild(btn);
        frag.appendChild(li);
      });

      listEl.appendChild(frag);
    };

    drawList('All');

    if (filterBar) {
      filterBar.addEventListener('click', (e) => {
        const pill = e.target.closest('.nv-filter-pill');
        if (!pill) return;
        filterBar.querySelectorAll('.nv-filter-pill').forEach((p) => {
          const active = p === pill;
          p.classList.toggle('is-active', active);
          p.setAttribute('aria-pressed', String(active));
        });
        drawList(pill.dataset.cat || 'All');
      });
    }
  }

  // ==========================================================================
  // Capture inspector
  // ==========================================================================
  function initPlateModal() {
    const dialog = document.getElementById('nv-plate-modal');
    if (!dialog) return { openById: () => {} };

    const matEl = document.getElementById('nv-modal-mat');
    const spotlightEl = document.getElementById('nv-modal-spotlight');
    const imgEl = document.getElementById('nv-modal-img');
    const toggleWrap = document.getElementById('nv-modal-media-toggle');
    const plateNoteEl = document.getElementById('nv-modal-plate-note');
    const indexEl = document.getElementById('nv-modal-index');
    const titleEl = document.getElementById('nv-modal-title');
    const metaEl = document.getElementById('nv-modal-meta');
    const headlineEl = document.getElementById('nv-modal-headline');
    const aboutEl = document.getElementById('nv-modal-about');
    const featuresEl = document.getElementById('nv-modal-features');
    const specsEl = document.getElementById('nv-modal-specs');
    const counterEl = document.getElementById('nv-modal-counter');
    const closeBtn = document.getElementById('nv-modal-close');
    const prevBtn = document.getElementById('nv-modal-prev');
    const nextBtn = document.getElementById('nv-modal-next');

    let currentIdx = 0;

    const setMediaView = (mod, view) => {
      const isWide = view === 'preview' && Boolean(mod.preview);
      matEl.classList.toggle('is-wide', isWide);
      imgEl.src = isWide ? (playRecordings ? mod.preview : mod.canvasPlate) : mod.iconUrl;
      zoomBtn.disabled = !isWide;
      const capture = captures.find((item) => item.id === mod.id);
      imgEl.alt = isWide ? (capture?.alt || 'SkyStrike workspace for ' + mod.name) : 'SkyStrike badge';
      plateNoteEl.textContent = isWide
        ? `Desktop Capture · ${stills.has(mod.id) && playRecordings ? (mod.id === 'skystrike-win' ? 'Paint time-lapse' : 'Screen recording') : 'Screenshot'}`
        : `SkyStrike Module ${mod.plateNum} · 100% Pure Rust Companion (Windows, Linux, macOS)`;

      toggleWrap.querySelectorAll('.nv-media-tab').forEach((tab) => {
        tab.classList.toggle('is-active', tab.dataset.view === (isWide ? 'preview' : 'icon'));
      });
    };

    motion.addEventListener('change', () => {
      if (dialog.open && matEl.classList.contains('is-wide')) {
        setMediaView(MODULES[currentIdx], 'preview');
      }
    });

    const render = (idx) => {
      resetZoom();
      dialog.querySelector('.nv-modal-body').scrollTop = 0;
      dialog.querySelector('.nv-modal-shell').scrollTop = 0;
      currentIdx = ((idx % MODULES.length) + MODULES.length) % MODULES.length;
      const mod = MODULES[currentIdx];

      spotlightEl.style.setProperty('--modal-color', mod.color);
      indexEl.textContent = `Module ${mod.plateNum} of ${MODULES.length} · ${mod.category}`;
      titleEl.textContent = mod.name;
      metaEl.textContent = mod.meta;
      headlineEl.textContent = mod.headline;
      aboutEl.textContent = mod.about;
      counterEl.textContent = `${mod.plateNum} / ${MODULES.length}`;

      featuresEl.innerHTML = '';
      (mod.features || []).forEach((f) => {
        const li = document.createElement('li');
        li.innerHTML = `<strong>${f.title}</strong><br>${f.text}`;
        featuresEl.appendChild(li);
      });

      specsEl.innerHTML = '';
      Object.entries(mod.specs || {}).forEach(([k, v]) => {
        const wrap = document.createElement('div');
        wrap.innerHTML = `<dt>${k}</dt><dd>${v}</dd>`;
        specsEl.appendChild(wrap);
      });

      toggleWrap.hidden = !mod.useRealLogo;
      setMediaView(mod, 'preview');
    };

    let isZoomed = false;
    let zoomBtn = null;
    let fsBtn = null;

    const resetZoom = () => {
      isZoomed = false;
      matEl?.classList.remove('is-zoomed');
      if (imgEl) {
        imgEl.style.transform = '';
        imgEl.style.transformOrigin = 'center center';
      }
      if (zoomBtn) {
        zoomBtn.classList.remove('is-active');
        zoomBtn.textContent = 'Zoom 2.2×';
      }
    };

    const applyZoomOrigin = (e) => {
      if (!matEl || !imgEl) return;
      const r = matEl.getBoundingClientRect();
      const px = clamp(((e.clientX - r.left) / (r.width || 1)) * 100, 0, 100);
      const py = clamp(((e.clientY - r.top) / (r.height || 1)) * 100, 0, 100);
      imgEl.style.transformOrigin = `${px.toFixed(1)}% ${py.toFixed(1)}%`;
    };

    const toggleZoom = (ev) => {
      if (!matEl?.classList.contains('is-wide')) return;
      isZoomed = !isZoomed;
      matEl.classList.toggle('is-zoomed', isZoomed);
      if (isZoomed) {
        if (ev && typeof ev.clientX === 'number') applyZoomOrigin(ev);
        if (imgEl) imgEl.style.transform = 'scale(2.2)';
        if (zoomBtn) {
          zoomBtn.classList.add('is-active');
          zoomBtn.textContent = 'Reset Zoom';
        }
      } else {
        resetZoom();
      }
    };

    const mediaCol = matEl?.parentElement;
    if (mediaCol && !mediaCol.querySelector('.nv-modal-zoom-bar')) {
      const bar = document.createElement('div');
      bar.className = 'nv-modal-zoom-bar';
      zoomBtn = document.createElement('button');
      zoomBtn.type = 'button';
      zoomBtn.className = 'nv-modal-zoom-btn';
      zoomBtn.textContent = 'Zoom 2.2×';
      zoomBtn.addEventListener('click', () => toggleZoom());

      fsBtn = document.createElement('button');
      fsBtn.type = 'button';
      fsBtn.className = 'nv-modal-zoom-btn';
      fsBtn.textContent = 'Full Screen';
      fsBtn.addEventListener('click', () => {
        const full = dialog.classList.toggle('is-fullscreen-view');
        resetZoom();
        fsBtn.classList.toggle('is-active', full);
        fsBtn.textContent = full ? 'Exit Full Screen' : 'Full Screen';
      });

      bar.appendChild(zoomBtn);
      bar.appendChild(fsBtn);
      mediaCol.insertBefore(bar, plateNoteEl);
    }

    matEl?.addEventListener('click', (e) => {
      if (!matEl.classList.contains('is-wide')) return;
      toggleZoom(e);
    });
    matEl?.addEventListener('pointermove', (e) => {
      if (isZoomed) applyZoomOrigin(e);
    }, { passive: true });

    toggleWrap.addEventListener('click', (e) => {
      const tab = e.target.closest('.nv-media-tab');
      if (!tab) return;
      resetZoom();
      setMediaView(MODULES[currentIdx], tab.dataset.view);
    });

    const resetView = () => {
      resetZoom();
      dialog.classList.remove('is-fullscreen-view');
      if (fsBtn) {
        fsBtn.classList.remove('is-active');
        fsBtn.textContent = 'Full Screen';
      }
      document.body.classList.remove('is-modal-open');
    };

    closeBtn.addEventListener('click', () => dialog.close());
    prevBtn.addEventListener('click', () => render(currentIdx - 1));
    nextBtn.addEventListener('click', () => render(currentIdx + 1));

    dialog.addEventListener('close', resetView);
    dialog.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        render(currentIdx + (e.key === 'ArrowLeft' ? -1 : 1));
      }
    });

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      dialog.addEventListener('click', (e) => {
        if (e.target === dialog) dialog.close();
      });
    }

    const openById = (id) => {
      const mod = MODULE_BY_ID.get(id) || MODULES[0];
      render(mod.index);
      document.body.classList.add('is-modal-open');
      if (!dialog.open) dialog.showModal();
      closeBtn.focus({ preventScroll: true });
    };

    document.querySelectorAll('[data-open-id]').forEach((el) => {
      el.addEventListener('click', () => openById(el.dataset.openId));
    });

    return { openById };
  }

  const byId = (id) => document.getElementById(id);

  function initDrawers() {
    const about = byId('nv-about-card');
    const chapters = byId('nv-chapters-drawer');
    const aboutButton = byId('nv-about-btn');
    const chapterButton = byId('nv-chapters-btn');
    const background = document.querySelectorAll('.nv-chrome, .nv-main, .nv-skip, .nv-progress-pill');
    let active;
    let opener;

    const close = () => {
      if (!active) return;
      active.panel.classList.remove('is-open');
      active.panel.inert = true;
      active.backdrop.classList.remove('is-open');
      active.button.setAttribute('aria-expanded', 'false');
      document.body.classList.remove('is-drawer-open');
      active = null;
      background.forEach((el) => { el.inert = false; });
      opener.focus({ preventScroll: true });
    };

    const open = (panel, button, backdrop) => {
      if (active) close();
      else opener = button;
      active = { panel, button, backdrop };
      background.forEach((el) => { el.inert = true; });
      document.body.classList.add('is-drawer-open');
      panel.classList.add('is-open');
      panel.inert = false;
      backdrop.classList.add('is-open');
      button.setAttribute('aria-expanded', 'true');
      panel.querySelector('button').focus({ preventScroll: true });
    };

    const openChapters = () => open(chapters, chapterButton, byId('nv-chapters-backdrop'));
    aboutButton.addEventListener('click', () => open(about, aboutButton, byId('nv-about-backdrop')));
    chapterButton.addEventListener('click', openChapters);
    byId('nv-open-chapters-from-about').addEventListener('click', openChapters);

    document.querySelectorAll('.nv-overlay-backdrop, .nv-about-card a, #nv-about-close, #nv-chapters-close')
      .forEach((el) => el.addEventListener('click', close));
    document.querySelectorAll('[data-jump], #nv-open-index-btn').forEach((button) => {
      button.addEventListener('click', () => {
        close();
        location.hash = button.dataset.jump || '#ch-download';
      });
    });
    document.addEventListener('keydown', (e) => {
      if (!active) return;
      if (e.key === 'Escape') close();
      if (e.key !== 'Tab') return;
      const items = active.panel.querySelectorAll('a, button');
      const end = items[items.length - 1];
      if (document.activeElement === (e.shiftKey ? items[0] : end)) {
        e.preventDefault();
        (e.shiftKey ? end : items[0]).focus();
      }
    });
  }

  function initGallery() {
    const section = byId('ch-timeline');
    const sticky = section.querySelector('.nv-timeline-sticky');
    const track = byId('nv-scrubber-track');
    const stops = [...document.querySelectorAll('.nv-scrub-stop')];
    const title = byId('nv-focal-title-link');
    const image = byId('nv-focal-img');
    const toggle = byId('nv-motion-toggle');
    const prev = byId('nv-scrub-prev');
    const next = byId('nv-scrub-next');
    const last = captures.length - 1;
    let current = -1;

    function show(index) {
      const item = captures[index];
      const mod = MODULE_BY_ID.get(item.id);
      current = index;
      prev.disabled = index === 0;
      next.disabled = index === last;
      const pct = (100 * index / last) + '%';
      byId('nv-scrubber-fill').style.width = pct;
      byId('nv-scrubber-thumb').style.left = pct;
      track.setAttribute('aria-valuenow', index + 1);
      track.setAttribute('aria-valuetext', item.title);
      stops.forEach((stop, i) => {
        stop.classList.toggle('is-active', i === index);
        stop.setAttribute('aria-pressed', i === index);
      });
      byId('nv-focal-vitrine').style.setProperty('--relic-color', mod.color);
      byId('nv-focal-btn').dataset.openId = item.id;
      title.dataset.openId = item.id;
      title.textContent = item.title;
      byId('nv-focal-narrative').textContent = item.description;
      image.src = playRecordings ? mod.preview : mod.canvasPlate;
      image.alt = item.alt;
      toggle.hidden = !item.still;
      toggle.textContent = playRecordings ? 'Show still' : 'Play recording';
    }

    const pinned = () => getComputedStyle(sticky).position === 'sticky';
    function jump(i) {
      const index = clamp(i, 0, last);
      if (pinned()) {
        const span = section.offsetHeight - sticky.offsetHeight;
        window.scrollTo(0, section.offsetTop + span * index / last);
      }
      show(index);
    }
    stops.forEach((button, i) => button.addEventListener('click', () => jump(i)));
    prev.addEventListener('click', () => jump(current - 1));
    next.addEventListener('click', () => jump(current + 1));
    toggle.addEventListener('click', () => {
      playRecordings = !playRecordings;
      show(current);
    });
    track.addEventListener('keydown', (e) => {
      const keys = {
        Home: 0, End: last, ArrowUp: current + 1, ArrowRight: current + 1,
        ArrowDown: current - 1, ArrowLeft: current - 1,
      };
      if (Object.hasOwn(keys, e.key)) {
        e.preventDefault();
        jump(keys[e.key]);
      }
    });
    const drag = (e) => {
      const rect = track.getBoundingClientRect();
      const index = Math.round(last * clamp((e.clientX - rect.left) / rect.width, 0, 1));
      if (index !== current) jump(index);
    };
    track.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      track.setPointerCapture(e.pointerId);
      drag(e);
    });
    track.addEventListener('pointermove', (e) => {
      if (track.hasPointerCapture(e.pointerId)) drag(e);
    });
    motion.addEventListener('change', () => show(current));

    show(0);
    return () => {
      if (!pinned()) return;
      const span = section.offsetHeight - sticky.offsetHeight;
      const index = Math.round(last * clamp((window.scrollY - section.offsetTop) / span, 0, 1));
      if (current !== index) show(index);
    };
  }

  function initStage(engine) {
    const syncGallery = initGallery();
    const sections = [...document.querySelectorAll('[data-tint]')];
    const nav = [...document.querySelectorAll('.nv-links a')];
    const dots = [...document.querySelectorAll('[data-pill-ch]')];
    const items = [...document.querySelectorAll('[data-drawer-ch]')];
    const chrome = document.querySelector('.nv-chrome');
    const film = byId('ch-film');
    const gallery = byId('ch-timeline');
    const ecosystem = byId('ch-ecosystem');
    let scheduled = false;
    let frame = 0;

    // Stop redrawing when the gallery is off screen or the visitor prefers stills.
    function tick(now) {
      frame = 0;
      engine.render(now);
      const moving = !REDUCED_MOTION && (engine.sphereWeight > 0 || engine.galleryWeight > 0);
      const fading = engine.bgRgb.some((v, i) => Math.abs(v - engine.targetBgRgb[i]) > 0.4);
      if (moving || fading) requestFrame();
    }

    function requestFrame() {
      if (engine && !frame) frame = requestAnimationFrame(tick);
    }

    function update() {
      scheduled = false;
      const y = window.scrollY;
      const vh = window.innerHeight;
      const width = window.innerWidth;
      const max = Math.max(1, document.documentElement.scrollHeight - vh);
      const progress = clamp(y / max, 0, 1);
      let section = sections[0];
      for (const el of sections) {
        if (el.offsetTop <= y + vh * 0.44) section = el;
      }
      const chapter = Math.max(1, Number(section.dataset.chapterId));
      const bounds = [gallery.offsetTop, film.offsetTop, ecosystem.offsetTop, max];
      chrome.classList.toggle('is-docked', y > 20);
      byId('nv-pill-fill').style.height = (progress * 100) + '%';
      dots.forEach((el, i) => el.classList.toggle('is-active', chapter === i + 1));
      items.forEach((el, i) => {
        el.classList.toggle('is-active', chapter === i + 1);
        const fraction = clamp((y - bounds[i]) / Math.max(1, bounds[i + 1] - bounds[i]), 0, 1);
        byId('nv-ch-bar-' + (i + 1)).style.width = (fraction * 100) + '%';
      });
      nav.forEach((a) => {
        if (a.hash === '#' + section.id) a.setAttribute('aria-current', 'location');
        else a.removeAttribute('aria-current');
      });
      syncGallery();

      if (!engine) return;
      const sphere = ecosystem.getBoundingClientRect();
      engine.setTargetTint(TINT_COLORS[section.dataset.tint]);
      engine.scrollProgress = progress;
      engine.heroCalm = clamp(1 - y / vh, 0, 1);
      engine.sphereWeight = smoothstep(vh * .86, vh * .07, sphere.top)
        * smoothstep(vh * .2, vh * .89, sphere.bottom);
      engine.galleryWeight = width >= 1200 && !REDUCED_MOTION
        ? smoothstep(0, gallery.offsetTop, y) * smoothstep(film.offsetTop, film.offsetTop - vh * .58, y)
        : 0;
      requestFrame();
    }

    function schedule() {
      if (!scheduled) requestAnimationFrame(update);
      scheduled = true;
    }
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    if (engine) {
      window.addEventListener('pointermove', () => {
        if (REDUCED_MOTION && engine.sphereWeight > 0) requestFrame();
      }, { passive: true });
      for (const img of [realLogoImg, ...plateImageCache.values()]) {
        img.addEventListener('load', requestFrame, { once: true });
      }
    }
    motion.addEventListener('change', schedule);
    new ResizeObserver(schedule).observe(document.body);
    update();
  }

  function initFilm() {
    const video = byId('launch-video');
    const jumps = [...document.querySelectorAll('[data-seek]')];
    const note = byId('nv-playback-note');
    const update = () => {
      let current = jumps[0];
      for (const button of jumps) {
        if (video.currentTime >= Number(button.dataset.seek)) current = button;
      }
      for (const button of jumps) {
        button.classList.toggle('is-active', current === button);
        if (current === button) button.setAttribute('aria-current', 'true');
        else button.removeAttribute('aria-current');
      }
    };
    function showError() {
      note.hidden = false;
      note.textContent = 'Playback is unavailable. Download the MP4 above or read the transcript below.';
    }
    video.addEventListener('error', showError);
    video.querySelector('source').addEventListener('error', showError);
    if (video.error || video.networkState === video.NETWORK_NO_SOURCE) showError();
    jumps.forEach((button) => button.addEventListener('click', async () => {
      try {
        video.currentTime = Number(button.dataset.seek);
        await video.play();
      } catch (error) {
        if (error.name !== 'AbortError') showError();
      }
    }));
    video.addEventListener('playing', () => { note.hidden = true; });
    video.addEventListener('timeupdate', update);
    video.addEventListener('seeking', update);
    video.addEventListener('seeked', update);
  }

  function initSetup() {
    const chips = [...document.querySelectorAll('[data-cursor]')];
    const select = (chip) => {
      chips.forEach((el) => {
        el.classList.toggle('is-active', el === chip);
        el.setAttribute('aria-pressed', el === chip);
      });
      byId('nv-cursor-note').textContent = MODULE_BY_ID.get('cursor-' + chip.dataset.cursor).summary;
    };
    chips.forEach((chip) => chip.addEventListener('click', () => select(chip)));
    select(chips[0]);

    const copy = byId('copy-verify-btn');
    const command = byId('verify-cmd');
    let timer;
    copy.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(command.textContent);
        copy.textContent = 'Copied';
      } catch {
        window.getSelection()?.selectAllChildren(command);
        copy.textContent = 'Copy selection';
      }
      clearTimeout(timer);
      timer = setTimeout(() => { copy.textContent = 'Copy'; }, 2600);
    });
  }

  async function initRelease() {
    // Leave stable links to GitHub Releases in place when offline or rate-limited.
    try {
      const response = await fetch('https://api.github.com/repos/Gerbzz/SkyStrike/releases/latest', {
        headers: { Accept: 'application/vnd.github+json' },
      });
      if (!response.ok) return;
      const release = await response.json();
      const zip = release.assets?.find((item) => item.name === 'SkyStrike-windows-x64.zip');
      if (!zip || !release.tag_name) return;
      const url = new URL(zip.browser_download_url);
      if (url.origin !== 'https://github.com' || !url.pathname.startsWith('/Gerbzz/SkyStrike/releases/download/')) return;
      for (const id of ['hero-download-btn', 'drawer-download-btn', 'closing-download-btn']) {
        byId(id).href = url.href;
      }
      byId('nv-version').textContent = '  ·  ' + release.tag_name;
      const size = zip.size ? ' · ' + (zip.size / 1048576).toFixed(1) + ' MiB' : '';
      byId('release-meta').textContent = release.tag_name + ' · Windows x64 ZIP' + size + ' · Linux x64 & macOS arm64 CI builds · MIT license';
    } catch {
      // A failed version lookup should never prevent a download.
    }
  }

  initDrawers();
  const modal = initPlateModal();
  renderCatalogueIndex(modal.openById);
  initSetup();
  initFilm();
  initRelease();

  const canvas = byId('sky-canvas');
  const engine = canvas.getContext('2d') ? new SkyStrikeSpatialEngine(canvas, modal.openById) : null;
  initStage(engine);
})();
