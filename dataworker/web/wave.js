// Decorative point grid. Draw once at high resolution and scale with the header.
export function dataWave() {
  const canvas = document.createElement("canvas");
  canvas.className = "wave";
  canvas.setAttribute("aria-hidden", "true");
  canvas.width = 1440;
  canvas.height = 240;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  ctx.scale(2, 2);
  const gradient = ctx.createLinearGradient(0, 0, 720, 0);
  gradient.addColorStop(0.22, "#48b5ff");
  gradient.addColorStop(0.48, "#3565ff");
  gradient.addColorStop(0.72, "#8562ff");
  ctx.fillStyle = gradient;
  for (let i = -90; i <= 90; i++) {
    const x = i / 90;
    const fade = Math.cos(x * Math.PI / 2) ** 2;
    for (let j = 0; j < 19; j++) {
      const z = j / 18;
      const y = 60 + (z - 0.5) * 47 + fade * (
        26 * Math.sin(8 * x + 3.6 * z - 0.7) + 10 * Math.sin(13 * x - 2 * z)
      );
      ctx.globalAlpha = fade * (0.92 - z * 0.56);
      ctx.beginPath();
      ctx.arc(360 + i * 3.8 + z * 24 - 12, y, 1.35 - z * 0.55, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return canvas;
}
