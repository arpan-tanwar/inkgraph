/**
 * @inkgraph/graph-core: IR schema, port type system, DAG compiler, content
 * hashing and tile planning.
 * Spec: docs/architecture.md.
 */
export * from "./schema.js";
export * from "./registry.js";
export { compileGraph, serializePlan, type CompileOptions, type CompileResult } from "./compiler.js";
export * from "./hash.js";
export * from "./tiles.js";
