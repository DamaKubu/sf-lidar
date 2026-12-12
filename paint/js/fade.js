const REFERENCE_DOSE = 320;
const YEARS_TO_SEE_BWS8 = 40;
const SEEN_FADE = 0.3;
const CHALK_MAX = 0.22;
const CHALK_YEARS = 14;
const GRIME_MAX = 0.32;
const GRIME_YEARS = 12;
const SHELTER_SKY_VIEW = 0.2;
const SPLASH_HEIGHT_M = 0.5;
const PLASTER = [228, 221, 209];
const GRIME = [96, 88, 76];

const PIGMENTS = [
  { name: "Titanium white", code: "PW6", bws: 8, rgb: [246, 244, 238] },
  { name: "Carbon black", code: "PBk7", bws: 8, rgb: [38, 36, 36] },
  { name: "Yellow ochre", code: "PY43", bws: 8, rgb: [201, 146, 52] },
  { name: "Red iron oxide", code: "PR101", bws: 8, rgb: [150, 58, 40] },
  { name: "Ultramarine blue", code: "PB29", bws: 8, rgb: [40, 56, 160] },
  { name: "Phthalo green", code: "PG7", bws: 8, rgb: [0, 112, 90] },
  { name: "Arylide yellow", code: "PY74", bws: 6, rgb: [250, 208, 30] },
  { name: "Naphthol red", code: "PR112", bws: 6, rgb: [214, 38, 44] },
  { name: "Rhodamine pink", code: "PR81", bws: 3, rgb: [232, 64, 150] },
  { name: "Methyl violet", code: "PV3", bws: 2, rgb: [112, 44, 168] },
];

function yearsToSeeFade(bws) {
  return YEARS_TO_SEE_BWS8 / Math.pow(2, 8 - bws);
}

function pigmentLoss(pigment, doseRel, years) {
  const rate = -Math.log(1 - SEEN_FADE) / yearsToSeeFade(pigment.bws);
  return 1 - Math.exp(-rate * doseRel * years);
}

function chalking(doseRel, years) {
  return CHALK_MAX * (1 - Math.exp(-doseRel * years / CHALK_YEARS));
}

function grime(sky, z, years) {
  const shelter = Math.min(1, Math.max(0, 1 - sky / SHELTER_SKY_VIEW));
  let splash = 0;
  if (z < SPLASH_HEIGHT_M) {
    splash = 1 - z / SPLASH_HEIGHT_M;
  }
  const exposure = 0.35 + 0.65 * Math.max(shelter, splash);
  return GRIME_MAX * exposure * (1 - Math.exp(-years / GRIME_YEARS));
}

function mixInto(out, a, b, t) {
  out[0] = a[0] + (b[0] - a[0]) * t;
  out[1] = a[1] + (b[1] - a[1]) * t;
  out[2] = a[2] + (b[2] - a[2]) * t;
}

function agedColour(out, pigmentIndex, doseRel, sky, z, years) {
  let base = PLASTER;
  if (pigmentIndex > 0) {
    const pigment = PIGMENTS[pigmentIndex - 1];
    mixInto(out, pigment.rgb, PLASTER, pigmentLoss(pigment, doseRel, years));
    base = [out[0], out[1], out[2]];
  }
  const grey = 0.3 * base[0] + 0.59 * base[1] + 0.11 * base[2];
  const chalkTarget = [(grey + 255) / 2, (grey + 255) / 2, (grey + 250) / 2];
  mixInto(out, base, chalkTarget, chalking(doseRel, years));
  const chalked = [out[0], out[1], out[2]];
  mixInto(out, chalked, GRIME, grime(sky, z, years));
}
