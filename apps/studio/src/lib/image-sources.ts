/**
 * Image resources behind `ImageSource.uri`: procedurally generated sample
 * plates (`plate://<id>`) and user uploads (`upload://<n>-<name>`).
 *
 * Every resource is raw RGBA8, sRGB-encoded, straight alpha, top row first:
 * the `RawImageData` layout `InkGraphRenderer.setImageResource` uploads
 * without conversion, and the layout the Split-Wipe Loupe and the RAW pixel
 * probe read.
 */
import type { GraphDocument } from "@inkgraph/graph-core";
import type { RawImageData } from "@inkgraph/gl-runtime";

import { plateIdFromUri } from "./presets";
import { generateSamplePlate, isSamplePlateId } from "./sample-plates";

export const UPLOAD_URI_SCHEME = "upload://";

/** Longest edge an uploaded image is scaled down to, to keep tiled renders interactive. */
export const MAX_UPLOAD_EDGE = 2048;

/** Accepted upload MIME types. */
export const ACCEPTED_IMAGE_TYPES: readonly string[] = ["image/png", "image/jpeg", "image/webp"];

export function isUploadUri(uri: string): boolean {
  return uri.startsWith(UPLOAD_URI_SCHEME);
}

/**
 * Point every `ImageSource` at `uri` and size the canvas to `width x height`.
 * Returns a new document; `doc` is not mutated.
 */
export function withImageSource(doc: GraphDocument, uri: string, width: number, height: number): GraphDocument {
  return {
    ...doc,
    canvas: { width, height },
    nodes: doc.nodes.map((n) => (n.type === "ImageSource" ? { ...n, params: { ...n.params, uri } } : n)),
  };
}

/** The `uri` of the first `ImageSource` node, or `null`. */
export function imageSourceUri(doc: GraphDocument): string | null {
  const node = doc.nodes.find((n) => n.type === "ImageSource");
  const uri = node?.params["uri"];
  return typeof uri === "string" ? uri : null;
}

/** Scale `width x height` down (never up) so the longest edge is at most `maxEdge`. */
export function fitWithin(width: number, height: number, maxEdge: number): { readonly width: number; readonly height: number } {
  const longest = Math.max(width, height);
  if (longest <= maxEdge) return { width, height };
  const s = maxEdge / longest;
  return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
}

/** A lowercase, URI-safe slug of a file name, without its extension. */
export function slugifyFileName(name: string): string {
  const base = name.replace(/\.[^.]*$/, "").toLowerCase();
  const slug = base.replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 32);
  return slug.length > 0 ? slug : "plate";
}

export interface UploadedImage extends RawImageData {
  readonly uri: string;
  readonly name: string;
}

/** Resolves image URIs to raw pixels. Sample plates are generated on first use and memoized. */
export class ImageSourceStore {
  readonly #plates = new Map<string, RawImageData>();
  readonly #uploads = new Map<string, UploadedImage>();
  #counter = 0;

  /** Raw pixels for `uri`, or `null` if the URI is unknown. */
  get(uri: string): RawImageData | null {
    const plateId = plateIdFromUri(uri);
    if (plateId !== null) {
      if (!isSamplePlateId(plateId)) return null;
      let plate = this.#plates.get(uri);
      if (plate === undefined) {
        const generated = generateSamplePlate(plateId);
        plate = { width: generated.width, height: generated.height, data: generated.data };
        this.#plates.set(uri, plate);
      }
      return plate;
    }
    return this.#uploads.get(uri) ?? null;
  }

  /** Register an upload under a fresh `upload://` URI (content keys hash the URI, so every upload gets its own). */
  addUpload(name: string, image: RawImageData): UploadedImage {
    this.#counter += 1;
    const uri = `${UPLOAD_URI_SCHEME}${this.#counter}-${slugifyFileName(name)}`;
    const entry: UploadedImage = { uri, name, width: image.width, height: image.height, data: image.data };
    this.#uploads.set(uri, entry);
    return entry;
  }

  getUpload(uri: string): UploadedImage | null {
    return this.#uploads.get(uri) ?? null;
  }
}

/**
 * Decode a PNG/JPEG/WebP file to raw top-row-first sRGB RGBA8 through an
 * offscreen 2D canvas. No color-space conversion, no premultiplication on
 * decode; images larger than {@link MAX_UPLOAD_EDGE} are scaled down.
 * Browser only.
 */
export async function decodeImageFile(file: Blob, maxEdge = MAX_UPLOAD_EDGE): Promise<RawImageData> {
  if (file.type !== "" && !ACCEPTED_IMAGE_TYPES.includes(file.type)) {
    throw new Error(`unsupported image type ${file.type}; drop a PNG, JPEG or WebP`);
  }
  const bitmap = await createImageBitmap(file, {
    colorSpaceConversion: "none",
    premultiplyAlpha: "none",
    imageOrientation: "from-image",
  });
  try {
    const { width, height } = fitWithin(bitmap.width, bitmap.height, maxEdge);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true, colorSpace: "srgb" });
    if (ctx === null) throw new Error("2D canvas is unavailable for image decoding");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bitmap, 0, 0, width, height);
    const pixels = ctx.getImageData(0, 0, width, height);
    return { width, height, data: new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength) };
  } finally {
    bitmap.close();
  }
}
