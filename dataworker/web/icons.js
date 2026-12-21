// Interface glyphs: lucide ("tree" is drawn locally) (ISC) via taste-skill icons.mjs; see assets/icons/icons-credits.json.
const P = {
  "plus": '<path d="M5 12h14M12 5v14"/>',
  "history": '<path d="M3 11a9 9 0 1 1 2 7M3 4v7h7m2-4v5l3 2"/>',
  "book": '<path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14"/>',
  "panel": '<rect x="2" y="4" width="20" height="16" rx="3"/><path d="M9 4v16"/>',
  "right": '<path d="m9 6 6 6-6 6"/>',
  "moon": '<path d="M20.8 13A9 9 0 1 1 11 3.2 7.5 7.5 0 0 0 20.8 13Z"/>',
  "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  "arrow": '<path d="M4 12h16m-7-7 7 7-7 7"/>',
  "diagonal": '<path d="M6 18 18 6M6 6h12v12"/>',
  "refresh": '<path d="M20 4v6h-6M4 20v-6h6M4.5 9a8 8 0 0 1 15.3 1m-15.6 4a8 8 0 0 0 15.3 1"/>',
  "server": '<rect x="3" y="3" width="18" height="7" rx="2"/><rect x="3" y="14" width="18" height="7" rx="2"/><path d="M7 6.5h.1M7 17.5h.1"/>',
  "check": "<path d=\"M20 6L9 17l-5-5\"/>",
  "chevron-down": "<path d=\"m6 9l6 6l6-6\"/>",
  "circle-alert": "<g><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"M12 8v4m0 4h.01\"/></g>",
  "clock": "<g><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"M12 6v6l4 2\"/></g>",
  "copy": "<g><rect width=\"14\" height=\"14\" x=\"8\" y=\"8\" rx=\"2\" ry=\"2\"/><path d=\"M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2\"/></g>",
  "database": "<g><ellipse cx=\"12\" cy=\"5\" rx=\"9\" ry=\"3\"/><path d=\"M3 5v14a9 3 0 0 0 18 0V5\"/><path d=\"M3 12a9 3 0 0 0 18 0\"/></g>",
  "download": "<g><path d=\"M12 15V3m9 12v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/><path d=\"m7 10l5 5l5-5\"/></g>",
  "file-text": "<g><path d=\"M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z\"/><path d=\"M14 2v5a1 1 0 0 0 1 1h5M10 9H8m8 4H8m8 4H8\"/></g>",
  "flask-conical": "<path d=\"M14 2v6a2 2 0 0 0 .245.96l5.51 10.08A2 2 0 0 1 18 22H6a2 2 0 0 1-1.755-2.96l5.51-10.08A2 2 0 0 0 10 8V2M6.453 15h11.094M8.5 2h7\"/>",
  "list-checks": "<path d=\"M13 5h8m-8 7h8m-8 7h8M3 17l2 2l4-4M3 7l2 2l4-4\"/>",
  "help": "<g><path d=\"M2.992 16.342a2 2 0 0 1 .094 1.167l-1.065 3.29a1 1 0 0 0 1.236 1.168l3.413-.998a2 2 0 0 1 1.099.092a10 10 0 1 0-4.777-4.719\"/><path d=\"M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3m.08 4h.01\"/></g>",
  "play": "<path d=\"M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z\"/>",
  "search": "<g><path d=\"m21 21l-4.34-4.34\"/><circle cx=\"11\" cy=\"11\" r=\"8\"/></g>",
  "shield-check": "<g><path d=\"M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z\"/><path d=\"m9 12l2 2l4-4\"/></g>",
  "square": "<rect width=\"18\" height=\"18\" x=\"3\" y=\"3\" rx=\"2\"/>",
  "wifi-off": "<path d=\"M12 20h.01M8.5 16.429a5 5 0 0 1 7 0M5 12.859a10 10 0 0 1 5.17-2.69m8.83 2.69a10 10 0 0 0-2.007-1.523M2 8.82a15 15 0 0 1 4.177-2.643M22 8.82a15 15 0 0 0-11.288-3.764M2 2l20 20\"/>",
  "tree": "<g><circle cx=\"6\" cy=\"5\" r=\"2.2\"/><circle cx=\"18\" cy=\"12\" r=\"2.2\"/><circle cx=\"6\" cy=\"19\" r=\"2.2\"/><path d=\"M6 7.2v9.6M6 12h9.8\"/></g>",
  "upload": "<g><path d=\"M12 3v12m5-7l-5-5l-5 5\"/><path d=\"M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/></g>",
  "x": "<path d=\"M18 6L6 18M6 6l12 12\"/>",
};
export function icon(name, size = 16) {
  const t = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  t.setAttribute("viewBox", "0 0 24 24"); t.setAttribute("width", size); t.setAttribute("height", size);
  t.setAttribute("fill", "none"); t.setAttribute("stroke", "currentColor"); t.setAttribute("stroke-width", "2");
  t.setAttribute("stroke-linecap", "round"); t.setAttribute("stroke-linejoin", "round"); t.setAttribute("aria-hidden", "true");
  // static trusted markup from the table above, never user text
  t.innerHTML = P[name] || "";
  return t;
}
