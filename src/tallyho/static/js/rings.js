// Ground-distance range rings + the dark "casing" that keeps light overlay
// colors legible on the light OSM tiles. Shared by the dashboard map and the
// locations page; needs the vendored Leaflet global `L`.
//
// Kilometer-scale rings are polygons, not L.circle: the canvas renderer never
// clips circles, so once zoomed well inside one, a dashed ring's dash pattern
// is still rasterized along the FULL circumference (megapixels of off-screen
// arc) on every redraw - that made high zoom laggy. Polygons go through
// Leaflet's viewport clipping, so only the visible arc is stroked. Vertices
// come from the spherical destination-point formula (a true ground-distance
// ring); longitudes are left unwrapped so a ring straddling the antimeridian
// stays contiguous. smoothFactor:0 because Leaflet's default per-zoom
// simplification collapses a small on-screen ring to a visibly cornered
// ~12-gon when zoomed out; 120 unsimplified vertices are cheap to stroke.
const RING_VERTICES = 120;
export const ringLatLngs = (lat, lon, radiusM) => {
  const d = radiusM / 6371000, la = lat * Math.PI / 180;
  const sinLa = Math.sin(la), cosLa = Math.cos(la);
  const sinD = Math.sin(d), cosD = Math.cos(d);
  const pts = [];
  for (let i = 0; i < RING_VERTICES; i++) {
    const th = 2 * Math.PI * i / RING_VERTICES;
    const la2 = Math.asin(sinLa * cosD + cosLa * sinD * Math.cos(th));
    const dLon = Math.atan2(Math.sin(th) * sinD * cosLa,
                            cosD - sinLa * Math.sin(la2));
    pts.push([la2 * 180 / Math.PI, lon + dLon * 180 / Math.PI]);
  }
  return pts;
};
export const ringPolygon = (lat, lon, radiusM, opts) =>
  L.polygon(ringLatLngs(lat, lon, radiusM), { smoothFactor: 0, ...opts });

// Casing: the same geometry drawn first, wider, in near-black at low opacity.
// Light strokes (#7bd88f watch rings, #5ad1c8 tracks) measured ~1.5:1 against
// the tiles; a dark halo gives them an edge without changing their color.
export const CASING = "#0b0f14";
export function cased(makeLayer, opts, group) {
  const w = opts.weight ?? 2;
  // thin (1px) rings get a subtler halo, or the halo outweighs the color
  const thin = w < 2;
  const casing = makeLayer({ ...opts, color: CASING, weight: w + (thin ? 1.5 : 2.5),
    opacity: Math.min(thin ? 0.3 : 0.5, (opts.opacity ?? 1) * 0.6), fill: false,
    dashArray: null, interactive: false });
  const line = makeLayer(opts);
  if (group) { casing.addTo(group); line.addTo(group); }
  return line;
}
