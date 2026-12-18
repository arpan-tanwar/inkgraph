// INKGRAPH color helpers. Pure functions, no uniforms.
//
// Working space everywhere is linear-light sRGB primaries with premultiplied
// alpha (architecture.md section 2). sRGB encoding happens only at the edges:
// decoding source images and encoding the final output.

// --- sRGB transfer function (IEC 61966-2-1, exact piecewise form) ---

float srgbToLinear(float c) {
  c = max(c, 0.0);
  return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

vec3 srgbToLinear(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(hi, lo, vec3(lessThanEqual(c, vec3(0.04045))));
}

float linearToSrgb(float c) {
  c = max(c, 0.0);
  return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

vec3 linearToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, vec3(lessThanEqual(c, vec3(0.0031308))));
}

// Relative luminance of linear Rec. 709 / sRGB primaries.
float lumaRec709(vec3 linearRgb) {
  return dot(linearRgb, vec3(0.2126, 0.7152, 0.0722));
}

// --- OKLab (Bjorn Ottosson, 2020) ---

vec3 inkCbrt(vec3 x) {
  return sign(x) * pow(abs(x), vec3(1.0 / 3.0));
}

vec3 linearRgbToOklab(vec3 c) {
  vec3 lms = vec3(
    0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b,
    0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b,
    0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b
  );
  vec3 l = inkCbrt(lms);
  return vec3(
    0.2104542553 * l.x + 0.7936177850 * l.y - 0.0040720468 * l.z,
    1.9779984951 * l.x - 2.4285922050 * l.y + 0.4505937099 * l.z,
    0.0259040371 * l.x + 0.7827717662 * l.y - 0.8086757660 * l.z
  );
}

vec3 oklabToLinearRgb(vec3 lab) {
  vec3 l = vec3(
    lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z,
    lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z,
    lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z
  );
  vec3 lms = l * l * l;
  return vec3(
    4.0767416621 * lms.x - 3.3077115913 * lms.y + 0.2309699292 * lms.z,
    -1.2684380046 * lms.x + 2.6097574011 * lms.y - 0.3413193965 * lms.z,
    -0.0041960863 * lms.x - 0.7034186147 * lms.y + 1.7076147010 * lms.z
  );
}

// --- Premultiplied alpha ---

vec4 premultiply(vec4 straight) {
  return vec4(straight.rgb * straight.a, straight.a);
}

vec4 unpremultiply(vec4 premul) {
  return premul.a > 0.0 ? vec4(premul.rgb / premul.a, premul.a) : vec4(0.0);
}
