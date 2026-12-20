import { compileGraph } from "@inkgraph/graph-core";
import { describe, expect, it } from "vitest";

import {
  ImageSourceStore,
  UPLOAD_URI_SCHEME,
  fitWithin,
  imageSourceUri,
  isUploadUri,
  slugifyFileName,
  withImageSource,
} from "../src/lib/image-sources";
import { getPreset, plateUri } from "../src/lib/presets";
import { PLATE_HEIGHT, PLATE_WIDTH, generateSamplePlate } from "../src/lib/sample-plates";

describe("withImageSource / imageSourceUri", () => {
  it("repoints every ImageSource and resizes the canvas without mutating the input", () => {
    const base = getPreset("mono_halftone").document;
    const next = withImageSource(base, "upload://1-cat", 640, 480);
    expect(next.canvas).toEqual({ width: 640, height: 480 });
    expect(imageSourceUri(next)).toBe("upload://1-cat");
    expect(imageSourceUri(base)).toBe(plateUri("plate_botanical_duo"));
    expect(base.canvas).toEqual({ width: PLATE_WIDTH, height: PLATE_HEIGHT });
    const result = compileGraph(next);
    expect(result.ok).toBe(true);
    const src = result.ok ? result.plan.passes.find((p) => p.node === "src") : undefined;
    expect(src?.resources).toEqual({ image: "upload://1-cat" });
  });
});

describe("fitWithin", () => {
  it("leaves images inside the limit alone", () => {
    expect(fitWithin(800, 600, 2048)).toEqual({ width: 800, height: 600 });
    expect(fitWithin(2048, 10, 2048)).toEqual({ width: 2048, height: 10 });
  });

  it("scales the longest edge down to the limit, keeping the aspect ratio", () => {
    expect(fitWithin(4096, 3072, 2048)).toEqual({ width: 2048, height: 1536 });
    expect(fitWithin(1000, 5000, 1000)).toEqual({ width: 200, height: 1000 });
    expect(fitWithin(10000, 1, 100)).toEqual({ width: 100, height: 1 });
  });
});

describe("slugifyFileName", () => {
  it("drops the extension and keeps a lowercase URI-safe slug", () => {
    expect(slugifyFileName("My Zine Cover (final).PNG")).toBe("my_zine_cover_final");
    expect(slugifyFileName("???.jpg")).toBe("plate");
  });
});

describe("ImageSourceStore", () => {
  it("generates sample plates on demand, byte-identical to generateSamplePlate, and memoizes them", () => {
    const store = new ImageSourceStore();
    const uri = plateUri("plate_step_wedge");
    const first = store.get(uri);
    expect(first).not.toBeNull();
    expect(first?.width).toBe(PLATE_WIDTH);
    expect(first?.data).toEqual(generateSamplePlate("plate_step_wedge").data);
    expect(store.get(uri)).toBe(first);
  });

  it("returns null for unknown plates and URIs", () => {
    const store = new ImageSourceStore();
    expect(store.get("plate://nope")).toBeNull();
    expect(store.get("https://example.com/a.png")).toBeNull();
  });

  it("gives every upload a fresh upload:// URI", () => {
    const store = new ImageSourceStore();
    const image = { width: 1, height: 1, data: new Uint8Array([1, 2, 3, 255]) };
    const a = store.addUpload("Cat.png", image);
    const b = store.addUpload("Cat.png", image);
    expect(a.uri).not.toBe(b.uri);
    expect(a.uri.startsWith(UPLOAD_URI_SCHEME)).toBe(true);
    expect(isUploadUri(a.uri)).toBe(true);
    expect(store.get(a.uri)?.data).toBe(image.data);
    expect(store.getUpload(b.uri)?.name).toBe("Cat.png");
  });
});
